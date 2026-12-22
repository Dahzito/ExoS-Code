from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from astropy.io import fits


FITS_FILENAME = (
    "MOBS_Cecilia_WASP-135_2020-06-18T01_13_55.668-0700_"
    "3d00798819df631514ae1598dc653958_WASP-135200618090017.FITS"
)
DEFAULT_FITS_PATH = (
    Path(
        r"C:\Users\Dahzito_08\OneDrive\Ambiente de Trabalho\EXOTIC - "
        r"Exoplanet Watch Data\Exoplanet Watch NASA Direct Data\WASP-135 b"
        r"\.FIT files"
    )
    / FITS_FILENAME
    / FITS_FILENAME
)
MISSING_VALUE = "—"


def read_fits_file(
    path: Path,
) -> tuple[list[fits.Header], list[str], list[tuple[int, ...] | None]]:
    with fits.open(path) as hdul:
        headers = [hdu.header.copy() for hdu in hdul]
        hdu_types = [type(hdu).__name__ for hdu in hdul]
        data_shapes = [
            tuple(hdu.data.shape) if hdu.data is not None else None for hdu in hdul
        ]
    return headers, hdu_types, data_shapes


class FitsHeaderVisualizer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("FITS Header Visualizer")
        self.root.geometry("900x600")
        self.root.minsize(650, 400)

        self.headers: list[fits.Header] = []
        self.hdu_types: list[str] = []
        self.data_shapes: list[tuple[int, ...] | None] = []
        self.path_text = tk.StringVar()
        self.hdu_selection = tk.StringVar()
        self.summary_values: dict[str, ttk.Label] = {}

        self._build_ui()
        self.load_file(DEFAULT_FITS_PATH)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        file_frame = ttk.Frame(self.root, padding=(12, 12, 12, 6))
        file_frame.grid(row=0, column=0, sticky="ew")
        file_frame.columnconfigure(0, weight=1)
        ttk.Entry(file_frame, textvariable=self.path_text, state="readonly").grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        ttk.Button(file_frame, text="Open FITS…", command=self.choose_file).grid(
            row=0, column=1
        )

        summary_frame = ttk.LabelFrame(
            self.root, text="Observation summary", padding=10
        )
        summary_frame.grid(row=1, column=0, sticky="ew", padx=12, pady=6)
        summary_frame.columnconfigure(1, weight=1)
        summary_frame.columnconfigure(3, weight=1)

        summary_fields = (
            ("Object", "OBJECT"),
            ("Observed", "DATE-OBS"),
            ("Telescope", "TELESCOP"),
            ("Instrument", "INSTRUME"),
            ("Exposure (s)", "EXPTIME"),
            ("Image size", "NAXIS1"),
        )
        for index, (label_text, key) in enumerate(summary_fields):
            row, pair = divmod(index, 2)
            column = pair * 2
            ttk.Label(summary_frame, text=f"{label_text}:").grid(
                row=row, column=column, sticky="w", padx=(0, 6), pady=2
            )
            value_label = ttk.Label(summary_frame, text=MISSING_VALUE)
            value_label.grid(
                row=row, column=column + 1, sticky="w", padx=(0, 18), pady=2
            )
            self.summary_values[key] = value_label

        self.summary_values["HDU"] = self._add_summary_field(
            summary_frame, "HDU:", row=3, column=0
        )
        self.summary_values["SHAPE"] = self._add_summary_field(
            summary_frame, "Data shape:", row=3, column=2
        )

        header_frame = ttk.LabelFrame(self.root, text="Header cards", padding=8)
        header_frame.grid(
            row=2, column=0, sticky="nsew", padx=12, pady=(0, 12)
        )
        header_frame.columnconfigure(0, weight=1)
        header_frame.rowconfigure(1, weight=1)

        selector_frame = ttk.Frame(header_frame)
        selector_frame.grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(selector_frame, text="HDU:").pack(side="left", padx=(0, 6))
        self.hdu_selector = ttk.Combobox(
            selector_frame,
            textvariable=self.hdu_selection,
            state="readonly",
            width=24,
        )
        self.hdu_selector.pack(side="left")
        self.hdu_selector.bind("<<ComboboxSelected>>", self._on_hdu_selected)

        table_frame = ttk.Frame(header_frame)
        table_frame.grid(row=1, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.header_table = ttk.Treeview(
            table_frame,
            columns=("keyword", "value", "comment"),
            show="headings",
        )
        self.header_table.heading("keyword", text="Keyword")
        self.header_table.heading("value", text="Value")
        self.header_table.heading("comment", text="Comment")
        self.header_table.column("keyword", width=150, stretch=False)
        self.header_table.column("value", width=240)
        self.header_table.column("comment", width=400)
        self.header_table.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.header_table.yview
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.header_table.configure(yscrollcommand=scrollbar.set)

    @staticmethod
    def _add_summary_field(
        parent: ttk.LabelFrame, label_text: str, row: int, column: int
    ) -> ttk.Label:
        ttk.Label(parent, text=label_text).grid(
            row=row, column=column, sticky="w", padx=(0, 6), pady=2
        )
        value_label = ttk.Label(parent, text=MISSING_VALUE)
        value_label.grid(row=row, column=column + 1, sticky="w", pady=2)
        return value_label

    def choose_file(self) -> None:
        selected_path = filedialog.askopenfilename(
            title="Select a FITS file",
            filetypes=(
                ("FITS files", "*.fits *.fit *.fts"),
                ("All files", "*.*"),
            ),
        )
        if selected_path:
            self.load_file(Path(selected_path))

    def load_file(self, path: Path) -> None:
        try:
            headers, hdu_types, data_shapes = read_fits_file(path)
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Could not open FITS file",
                f"Unable to read:\n{path}\n\n{error}",
                parent=self.root,
            )
            return

        self.headers = headers
        self.hdu_types = hdu_types
        self.data_shapes = data_shapes
        self.path_text.set(str(path))
        self.hdu_selector["values"] = [
            f"{index}: {hdu_type}" for index, hdu_type in enumerate(hdu_types)
        ]
        self.hdu_selector.current(0)
        self._show_hdu(0)

    def _on_hdu_selected(self, _event: tk.Event) -> None:
        selection = self.hdu_selector.current()
        if selection >= 0:
            self._show_hdu(selection)

    def _show_hdu(self, index: int) -> None:
        header = self.headers[index]
        shape = self.data_shapes[index]
        summary = {
            "OBJECT": header.get("OBJECT", MISSING_VALUE),
            "DATE-OBS": header.get("DATE-OBS", MISSING_VALUE),
            "TELESCOP": header.get("TELESCOP", MISSING_VALUE),
            "INSTRUME": header.get("INSTRUME", MISSING_VALUE),
            "EXPTIME": header.get("EXPTIME", MISSING_VALUE),
            "NAXIS1": (
                f"{header.get('NAXIS1')} × {header.get('NAXIS2')}"
                if "NAXIS1" in header and "NAXIS2" in header
                else MISSING_VALUE
            ),
            "HDU": f"{index}: {self.hdu_types[index]}",
            "SHAPE": (
                " × ".join(str(dimension) for dimension in reversed(shape))
                if shape
                else MISSING_VALUE
            ),
        }
        for key, value in summary.items():
            self.summary_values[key].configure(text=str(value))

        self.header_table.delete(*self.header_table.get_children())
        for card in header.cards:
            self.header_table.insert(
                "",
                "end",
                values=(card.keyword, str(card.value), card.comment),
            )


def main() -> None:
    root = tk.Tk()
    FitsHeaderVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
