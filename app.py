import functools
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("TK_SILENCE_DEPRECATION", "1")

import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

from achrom.calibration import calibrate
from achrom.pipeline import process_frame

RESULTS_DIR = Path("results")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("achrom.app")

def log_errors(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except KeyboardInterrupt:
            log.info("%s прервано пользователем", function.__name__)
            return None
        except Exception as error:
            log.exception("Сбой в %s", function.__name__)
            if args and getattr(args[0], "_root_alive", lambda: False)():
                messagebox.showerror(
                    "Ошибка",
                    "Не удалось выполнить операцию. Подробности записаны в app.log.",
                    parent=args[0].root,
                )
            return None
    return wrapper

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Коррекция хроматических аберраций")
        self.root.minsize(560, 170)
        self._busy = False
        self._closing = False
        self._result_queue = queue.Queue(maxsize=1)
        self._last_stem = "result"
        self._buttons = []

        toolbar = tk.Frame(root)
        toolbar.pack(fill=tk.X, padx=8, pady=(8, 4))

        load_button = tk.Button(
            toolbar,
            text="Загрузить снимок",
            command=self.load_photo,
            width=20,
        )
        load_button.pack(side=tk.LEFT, padx=(0, 8))
        self._buttons.append(load_button)

        self.defringe_var = tk.BooleanVar(value=True)
        cleanup_toggle = tk.Checkbutton(
            toolbar,
            text="Мягкое удаление остаточных цветных ореолов",
            variable=self.defringe_var,
            anchor="w",
        )
        cleanup_toggle.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.axial_var = tk.BooleanVar(value=False)
        axial_toggle = tk.Checkbutton(
            toolbar,
            text="Компенсация продольной аберрации",
            variable=self.axial_var,
            anchor="w",
        )
        axial_toggle.pack(side=tk.LEFT, fill=tk.X, expand=True)

        calib_row = tk.Frame(root)
        calib_row.pack(fill=tk.X, padx=8, pady=(0, 4))

        target_button = tk.Button(
            calib_row,
            text="Загрузить мишень…",
            command=self.load_target,
            width=20,
        )
        target_button.pack(side=tk.LEFT, padx=(0, 8))
        self._buttons.append(target_button)

        self._calibration = None
        self.calibration_var = tk.BooleanVar(value=False)
        self._calibration_toggle = tk.Checkbutton(
            calib_row,
            text="Калибровка по точечной мишени",
            variable=self.calibration_var,
            anchor="w",
            state=tk.DISABLED,
        )
        self._calibration_toggle.pack(side=tk.LEFT)
        self._calibration_label = tk.Label(
            calib_row, text="мишень не загружена", anchor="w"
        )
        self._calibration_label.pack(side=tk.LEFT, padx=(8, 0), fill=tk.X, expand=True)

        self.status = tk.Label(
            root,
            text=(
                "Выберите изображение. Сначала выполняется геометрическое "
                "совмещение каналов, затем — необязательная локальная "
                "коррекция цветных ореолов."
            ),
            anchor="w",
            justify=tk.LEFT,
            wraplength=760,
        )
        self.status.pack(fill=tk.X, padx=10, pady=8)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        log.info("GUI инициализирован")

    def _root_alive(self):
        if self._closing:
            return False
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def _on_close(self):
        self._closing = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _run_job(self, job):
        if self._busy or not self._root_alive():
            return
        self._busy = True
        while True:
            try:
                self._result_queue.get_nowait()
            except queue.Empty:
                break
        for button in self._buttons:
            button.config(state=tk.DISABLED)
        self.status.config(text="Обработка… интерфейс остаётся отзывчивым.")

        def worker():
            started = time.perf_counter()
            try:
                result = job()
                self._result_queue.put((True, result))
            except Exception as error:
                log.exception("Ошибка фоновой обработки")
                self._result_queue.put((False, error))
            finally:
                log.info("Фоновая задача завершилась за %.2fс", time.perf_counter() - started)

        threading.Thread(target=worker, daemon=True, name="achrom-worker").start()
        self.root.after(100, self._poll_pending)

    def _poll_pending(self):
        if not self._root_alive():
            return
        try:
            ok, result = self._result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_pending)
            return

        self._busy = False
        for button in self._buttons:
            button.config(state=tk.NORMAL)

        if not ok:
            messagebox.showerror(
                "Ошибка обработки",
                "Обработка не завершилась. Подробности записаны в app.log.",
                parent=self.root,
            )
            self.status.config(text="Обработка завершилась с ошибкой. См. app.log.")
            return

        try:
            self._display(*result)
        except Exception:
            log.exception("Не удалось показать результат; файлы уже сохранены")
            self.status.config(text="Файлы сохранены, но открыть просмотр не удалось.")

    @log_errors
    def load_photo(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return

        frame = self._read_image(path)
        if frame is None:
            messagebox.showerror(
                "Ошибка",
                "Не удалось прочитать изображение или формат не поддерживается.",
                parent=self.root,
            )
            return

        stem = self._safe_stem(Path(path).stem)
        self._last_stem = stem
        cleanup_enabled = bool(self.defringe_var.get())
        axial_enabled = bool(self.axial_var.get())
        calibration = None
        if self._calibration is not None and self.calibration_var.get():
            calibration = dict(self._calibration)
        log.info("Загружено %s (%dx%d)", path, frame.shape[1], frame.shape[0])
        self._run_job(
            lambda: self._process_job(
                frame, stem, cleanup_enabled, axial_enabled, calibration
            )
        )

    @log_errors
    def load_target(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите кадр точечной мишени",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return
        frame = self._read_image(path)
        if frame is None:
            messagebox.showerror(
                "Ошибка",
                "Не удалось прочитать кадр мишени.",
                parent=self.root,
            )
            return
        try:
            coeffs_red, coeffs_blue = calibrate(frame)
        except (TypeError, ValueError) as error:
            messagebox.showerror(
                "Ошибка",
                f"Кадр не подходит для калибровки: {error}",
                parent=self.root,
            )
            return
        self._calibration = {"r": coeffs_red, "b": coeffs_blue}
        self._calibration_toggle.config(state=tk.NORMAL)
        self.calibration_var.set(True)
        self._calibration_label.config(text=f"мишень: {Path(path).name}")
        log.info(
            "Калибровка по мишени %s: R=%s B=%s",
            path, coeffs_red, coeffs_blue,
        )

    @staticmethod
    def _read_image(path):
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
            if encoded.size == 0:
                return None
            return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error):
            log.exception("Не удалось прочитать файл %s", path)
            return None

    @staticmethod
    def _safe_stem(stem):
        value = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
        return value[:100] or "result"

    def _process_job(self, frame, prefix, cleanup_enabled, axial_enabled=False, calibration=None):
        started = time.perf_counter()
        log.info(
            "Начата обработка %dx%d; defringe=%s; axial=%s",
            frame.shape[1], frame.shape[0], cleanup_enabled, axial_enabled,
        )
        final_image, report, stages = process_frame(
            frame,
            enable_defringe=cleanup_enabled,
            enable_axial=axial_enabled,
            calibration=calibration,
            return_stages=True,
        )
        if axial_enabled and report.get("axial"):
            log.info(
                "Продольная аберрация: sigma B=%.2f R=%.2f, время=%.2fс",
                report["axial"]["sigma"]["b"], report["axial"]["sigma"]["r"],
                report["axial"]["time"],
            )
        geometry = report["geometry"]
        before = report["residual_before_geometry"]
        after = report["residual_after_geometry"]
        fringe = report["defringe"]

        log.info(
            "Геометрия: краёв=%d, итераций=%d, сдвиг peak B=%.3f R=%.3f px, "
            "support B=%.1f%% R=%.1f%%, время=%.2fс",
            geometry["edges"], geometry["iterations"],
            geometry["total_shift"]["b"], geometry["total_shift"]["r"],
            geometry["support"]["b"] * 100, geometry["support"]["r"] * 100,
            geometry["time"],
        )
        log.info(
            "Остаток геометрии B median/p95 %.3f/%.3f px -> %.3f/%.3f px; "
            "R %.3f/%.3f px -> %.3f/%.3f px",
            before["b"], before["b_p95"], after["b"], after["b_p95"],
            before["r"], before["r_p95"], after["r"], after["r_p95"],
        )
        log.info(
            "Дефринж: кандидатов=%d, исправлено пикселей=%d (%.3f%%), "
            "B/G/R=%s, время=%.2fс",
            fringe["candidate_pixels"], fringe["corrected_pixels"],
            fringe["changed"] * 100,
            fringe["changed_by_channel"], fringe["time"],
        )

        paths = self._write_outputs(prefix, stages, report)
        status = self._format_status(report, paths["directory"])
        log.info("Обработка %s завершена за %.2fс", prefix, time.perf_counter() - started)
        return stages["source"], stages["geometry"], final_image, paths, status

    def _write_outputs(self, prefix, stages, report):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        paths = {
            "after": RESULTS_DIR / (prefix + ".png"),
            "directory": str(RESULTS_DIR.resolve()),
        }
        self._write_image(paths["after"], stages["final"])
        log.info("Результат сохранён: %s", paths["after"])
        return paths

    @staticmethod
    def _write_image(path, image):
        ok, encoded = cv2.imencode(path.suffix, image)
        if not ok:
            raise OSError("OpenCV не смог закодировать изображение: %s" % path)
        encoded.tofile(str(path))

    @staticmethod
    def _format_metric(residual, channel, percentile):
        value = residual.get(channel + percentile, float("nan"))
        if not np.isfinite(value):
            return "н/д"
        return "%.2f" % value

    def _format_status(self, report, output_directory):
        geometry = report["geometry"]
        before = report["residual_before_geometry"]
        after = report["residual_after_geometry"]
        fringe = report["defringe"]
        shifts = geometry["total_shift"]
        return (
            "Геометрия: {iterations} ит., максимум B {blue:.2f}px / R {red:.2f}px.\n"
            "Остаток B median/p95: {b0}/{b1} → {b2}/{b3}px; "
            "R median/p95: {r0}/{r1} → {r2}/{r3}px.\n"
            "Надёжные края: B {sb:.0f}%, R {sr:.0f}%. Дефринж: "
            "{changed:.3f}% пикселей; подтверждённых кандидатов {candidates}.\n"
            "Файлы сохранены в {directory}."
        ).format(
            iterations=geometry["iterations"], blue=shifts["b"], red=shifts["r"],
            b0=self._format_metric(before, "b", ""),
            b1=self._format_metric(before, "b", "_p95"),
            b2=self._format_metric(after, "b", ""),
            b3=self._format_metric(after, "b", "_p95"),
            r0=self._format_metric(before, "r", ""),
            r1=self._format_metric(before, "r", "_p95"),
            r2=self._format_metric(after, "r", ""),
            r3=self._format_metric(after, "r", "_p95"),
            sb=geometry["support"]["b"] * 100,
            sr=geometry["support"]["r"] * 100,
            changed=fringe["changed"] * 100,
            candidates=fringe["candidate_pixels"],
            directory=output_directory,
        )

    def _display(self, before, geometry, after, paths, status):
        self.status.config(text=status, wraplength=900)
        log.info("Открытие результата %s", paths["after"])
        self._open_preview(paths["after"])

    @staticmethod
    def _open_preview(path):
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(
                    ["xdg-open", str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except OSError:
            log.exception("Не удалось открыть системный просмотрщик")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def _collect_cli_paths(args):
    paths = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            found = sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS)
            if not found:
                log.warning("Каталог %s не содержит изображений", p)
            paths.extend(found)
        else:
            paths.append(p)
    return paths

def _run_cli(args):
    axial = "--axial" in args
    args = [arg for arg in args if arg != "--axial"]
    calibration = None
    if "--cal" in args:
        index = args.index("--cal")
        if index + 1 >= len(args):
            print("Укажите путь к кадру мишени после --cal")
            return 2
        target_path = args[index + 1]
        del args[index:index + 2]
        target = App._read_image(target_path)
        if target is None:
            print(f"Не удалось прочитать кадр мишени {target_path}")
            return 2
        try:
            coeffs_red, coeffs_blue = calibrate(target)
        except (TypeError, ValueError) as error:
            print(f"Кадр {target_path} не подходит для калибровки: {error}")
            return 2
        calibration = {"r": coeffs_red, "b": coeffs_blue}
    paths = _collect_cli_paths(args)
    if not paths:
        print(
            "Использование: python app.py [--axial] [--cal <мишень>] "
            "<фото или каталог> [...] (без аргументов — GUI)"
        )
        return 2
    shim = App.__new__(App)
    failures = 0
    for i, path in enumerate(paths, 1):
        frame = App._read_image(path)
        if frame is None:
            log.error("[%d/%d] Пропуск %s: не удалось прочитать", i, len(paths), path)
            failures += 1
            continue
        stem = App._safe_stem(Path(path).stem)
        log.info("[%d/%d] Обработка %s (%dx%d)", i, len(paths), path, frame.shape[1], frame.shape[0])
        try:
            final, report, stages = process_frame(
                frame, enable_axial=axial, calibration=calibration,
                return_stages=True,
            )
            out = shim._write_outputs(stem, stages, report)
            print(f"[{i}/{len(paths)}] {path} -> {out['after']}")
            print("  " + shim._format_status(report, out["directory"]).replace("\n", "\n  "))
        except Exception:
            log.exception("[%d/%d] Ошибка обработки %s", i, len(paths), path)
            failures += 1
    return 1 if failures else 0

if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            log.info("Старт CLI: %d аргумент(ов)", len(sys.argv) - 1)
            raise SystemExit(_run_cli(sys.argv[1:]))
        log.info("Старт приложения")
        root = tk.Tk()
        App(root)
        root.mainloop()
        log.info("Успешный выход")
    except KeyboardInterrupt:
        log.info("Выход по Ctrl+C")
    except Exception:
        log.exception("Критический сбой приложения")
        raise
