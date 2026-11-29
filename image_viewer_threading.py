import os
import sys
import json
import tempfile
import subprocess
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import filedialog, messagebox
import pyvista as pv
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


# --------------------------------------------------
# MATPLOTLIB IMAGE VIEWER (with threaded image preloading)
# --------------------------------------------------

def matplotlib_viewer(image_paths, start_index=0):

    current_index = start_index
    total = len(image_paths)

    # Background loader: file reads happen in worker threads,
    # all drawing stays on the main (GUI) thread.
    executor = ThreadPoolExecutor(max_workers=4)
    futures = {}  # index -> Future (only nearby images are kept)

    def request(index):
        index %= total
        if index not in futures:
            futures[index] = executor.submit(plt.imread, image_paths[index])
        return futures[index]

    def prefetch(index):
        # Keep only previous / current / next images in memory
        wanted = {(index - 1) % total, index % total, (index + 1) % total}

        for key in list(futures):
            if key not in wanted:
                futures.pop(key).cancel()

        for key in wanted:
            request(key)

    fig, ax = plt.subplots(figsize=(10, 7))

    plt.subplots_adjust(bottom=0.18)

    def display_image(index):

        ax.clear()

        # Returns instantly if already preloaded, otherwise waits for it
        image = request(index).result()

        ax.imshow(image)
        ax.axis("off")

        filename = os.path.basename(image_paths[index])

        ax.set_title(
            "{} ({}/{})".format(
                filename,
                index + 1,
                total
            )
        )

        fig.canvas.draw_idle()

        # Start loading neighbours in the background
        prefetch(index)

    def next_image(event):

        nonlocal current_index

        current_index = (current_index + 1) % total

        display_image(current_index)

    def previous_image(event):

        nonlocal current_index

        current_index = (current_index - 1) % total

        display_image(current_index)

    # Navigation buttons
    ax_prev = plt.axes([0.35, 0.04, 0.13, 0.07])
    ax_next = plt.axes([0.52, 0.04, 0.13, 0.07])

    btn_prev = Button(ax_prev, "Previous")
    btn_next = Button(ax_next, "Next")

    btn_prev.on_clicked(previous_image)
    btn_next.on_clicked(next_image)

    # Keyboard navigation
    def keyboard_navigation(event):

        nonlocal current_index

        if event.key == "right":
            next_image(None)

        elif event.key == "left":
            previous_image(None)

    fig.canvas.mpl_connect(
        "key_press_event",
        keyboard_navigation
    )

    display_image(current_index)

    try:
        plt.show()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------
# PYVISTA 3D IMAGE VIEWER
# --------------------------------------------------


def open_pyvista_viewer(image_paths):

    plotter = pv.Plotter(window_size=(1000, 700))

    plotter.set_background("#202530")

    plotter.add_text(
        "IMAGE VIEWER",
        position="upper_edge",
        font_size=18,
        color="white"
    )

    # Button callback
    def open_matplotlib():

        data = {
            "image_paths": image_paths,
            "start_index": 0
        }

        temp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            delete=False
        )

        json.dump(data, temp)
        temp.close()

        subprocess.Popen([
            sys.executable,
            os.path.abspath(__file__),
            "--matplotlib",
            temp.name
        ])

    # Add button inside PyVista
    plotter.add_checkbox_button_widget(
        callback=lambda state: open_matplotlib()
        if state else None,
        value=False,
        position=(50, 50),
        size=40,
        color_on="green",
        color_off="white"
    )

    plotter.add_text(
        "Open Image Viewer",
        position=(100, 55),
        font_size=12,
        color="yellow"
    )

    plotter.show()


# --------------------------------------------------
# TKINTER MAIN GUI
# --------------------------------------------------

class ImageViewerApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Image Viewer Application")

        self.root.geometry("650x450")

        self.image_paths = []

        self.create_gui()

    def create_gui(self):

        title = tk.Label(
            self.root,
            text="IMAGE VIEWER",
            font=("Arial", 18, "bold")
        )

        title.pack(pady=15)

        # Browse button
        browse_button = tk.Button(
            self.root,
            text="Browse Images",
            command=self.browse_images,
            width=20,
            height=2
        )

        browse_button.pack(pady=10)

        # Selected image list
        self.listbox = tk.Listbox(
            self.root,
            width=75,
            height=12
        )

        self.listbox.pack(pady=10, padx=15)

        # Open PyVista button
        open_button = tk.Button(
            self.root,
            text="Open PyVista Viewer",
            command=self.open_viewer,
            bg="#2878C8",
            fg="white",
            font=("Arial", 11, "bold"),
            width=25,
            height=2
        )

        open_button.pack(pady=15)

        self.status = tk.Label(
            self.root,
            text="No images selected",
            fg="gray"
        )

        self.status.pack(pady=5)

    def browse_images(self):

        files = filedialog.askopenfilenames(
            title="Select Images",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All Files", "*.*")
            ]
        )

        if files:

            self.image_paths = list(files)

            self.listbox.delete(0, tk.END)

            for path in self.image_paths:

                self.listbox.insert(
                    tk.END,
                    os.path.basename(path)
                )

            self.status.config(
                text="{} images selected".format(
                    len(self.image_paths)
                ),
                fg="green"
            )

    def open_viewer(self):

        if not self.image_paths:

            messagebox.showwarning(
                "Warning",
                "Please select images first!"
            )

            return

        try:

            open_pyvista_viewer(
                self.image_paths
            )

        except Exception as error:

            messagebox.showerror(
                "PyVista Error",
                str(error)
            )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------


if __name__ == "__main__":

    mp.freeze_support()

    if len(sys.argv) > 1 and sys.argv[1] == "--matplotlib":

        json_file = sys.argv[2]

        with open(json_file, "r") as f:
            data = json.load(f)

        try:
            matplotlib_viewer(
                data["image_paths"],
                data["start_index"]
            )
        finally:
            os.remove(json_file)

    else:

        root = tk.Tk()

        app = ImageViewerApp(root)

        root.mainloop()
