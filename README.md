# EasySegmentator

A Windows desktop application (Python / PySide6) that segments images with Segment Anything Model 3 (SAM3, `facebook/sam3`) and saves the mask images to a local folder.

![screenshot]([docs/screenshot.png](https://github.com/user-attachments/assets/6469978a-1634-459f-aba6-26ade30759f8))

https://github.com/user-attachments/assets/6469978a-1634-459f-aba6-26ade30759f8

Note: this screenshot only illustrates the layout of the window. It was made with synthetic CT-like data, and the masks come from a stand-in for SAM3 (a threshold inside each box). It is not real SAM3 output. Boxes were drawn on one image out of 40 (image 21); "Run 3D segmentation" produced the masks of the other images.

## Features

- **Loading images**: one image or many, by file dialog, folder dialog or drag and drop
  - Colour images: PNG / JPEG / BMP / TIFF / WebP / GIF
  - DICOM: single-frame and multi-frame files (CT etc.), files without an extension, JPEG / JPEG-LS / JPEG 2000 / RLE compression. The slices of a series are sorted by position
  - NIfTI: `.nii` / `.nii.gz`. A volume is loaded as one image per slice (4D files: volume by volume)
- **Segmentation (SAM3)**
  - Automatic (a regular grid of points over the whole image; every object found is extracted)
  - Point (left click: include / right click: exclude; one mask per object number)
  - Bounding box (one mask per box)
  - Text (a short English noun phrase; every matching object is extracted)
  - Run on the current image only, or on all images
- **3D segmentation** (Bounding box mode)
  - Starts from the boxes drawn on one image and hands a box on from image to image, so that a whole stack of consecutive images is segmented
  - The box handed on is the bounding box of the mask plus a margin. An object ends at the image where its mask has no more pixels than a given number
  - Small separate regions are removed from the mask of every image; the size is set by the user
- **Editing bounding boxes**
  - Drag any edge or corner of an existing box to move it
  - Shift + drag moves the whole box; right click / Delete removes it
  - Boxes are kept per image and are not lost when you switch with Previous Image / Next Image
  - "Copy from previous image" / "Copy from next image" copy the boxes of the neighbouring image to the image on display
- **Display**
  - A 2D view (where you work) and a 3D view that stacks the masks of several images (not only CT: colour images are stacked as well)
  - Adjustable Window Width (WW) / Window Level (WL), CT presets
- **Saving** (PNG, into a folder of your choice)
  - `<image name>_mask.png`: binary mask (255 / 0)
  - `<image name>_label.png`: label image (pixel value = object number; 16 bit if there are 256 objects or more)
  - `<image name>_objNNN.png`: one mask per object (optional)
  - `<image name>_overlay.png`: the displayed image with the masks drawn over it (optional)

## Setup (Windows)

1. Install 64-bit Python 3.13 or 3.12 (https://www.python.org/downloads/)
2. Run `setup.bat` (creates `.venv` and installs PyTorch and the other packages; you choose the CPU build or the CUDA 12.6 build)
3. Run `run.bat`

By hand:

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m easysegmentator
```

### Getting the SAM3 model (first time only)

`facebook/sam3` is a gated model: access has to be requested (about 3.4 GB).

1. Request access at https://huggingface.co/facebook/sam3 and wait for the approval
2. Create an access token (Read) at https://huggingface.co/settings/tokens
3. Register it in the application: menu [Model] > [Set Hugging Face token...]

The model is downloaded automatically the first time a segmentation is run. To use a folder that was downloaded beforehand, choose [Model] > [Set model location...].

The token does not have to be written into the code. Instead of the menu, the `HF_TOKEN` environment variable can be used.

## Usage

| Operation | Effect |
| --- | --- |
| Previous Image / Next Image, PageUp / PageDown, Ctrl + wheel | Switch images |
| Wheel / middle button drag | Zoom / pan the 2D view |
| Drag (Bounding box mode) | Draw a new box |
| Drag an edge or a corner of a box | Move that edge / corner |
| Shift + drag inside a box | Move the whole box |
| Right click / Delete | Delete a box |
| Left click / right click / Ctrl + click (Point mode) | Include point / exclude point / delete a point |
| F5 | Run the segmentation on the current image |
| Run 3D segmentation (Bounding box mode) | Run the 3D segmentation from the boxes of the image on display |
| Ctrl + S | Save the mask images |

DICOM / NIfTI images are converted to 8 bit with the WW / WL on display, and that image is what SAM3 receives. Changing WW / WL changes the result.

### 3D segmentation

For data such as CT, where the position and the shape of an object change only a little from one image to the next.

1. In Bounding box mode, choose an image that shows the object clearly and draw a box around it (several boxes are possible; one box is one object).
2. Set the values in the "3D segmentation" box and press "Run 3D segmentation".

What happens:

1. The image on display is segmented with the boxes you drew.
2. Small separate regions are deleted from each mask ("Remove regions <=").
3. The bounding box of the mask that is left is enlarged by "Box margin" on every side (and cut off at the border of the image).
4. That box is applied to the neighbouring image, which is segmented.
5. Steps 2 to 4 are repeated. When a mask has **no more** pixels than "Stop at mask area <=", the object ends there. The mask that triggered the stop is not kept. An object also ends at the end of the stack.

| Setting | Default | Meaning |
| --- | --- | --- |
| Box margin | 5 px | Added on every side of the bounding box of a mask. Increase it if the object moves or grows a lot between neighbouring images |
| Remove regions <= | 20 px | On every image, the separate regions of a mask that have this many pixels or fewer are deleted. 0 switches the removal off |
| Stop at mask area <= | 50 px | Stop condition: an object ends when its mask has this many pixels or fewer |
| Direction | Both directions | Both directions: towards the next images and towards the previous images / Next images only / Previous images only |

Removal of small regions:

- A region is a group of mask pixels that touch each other at an edge or at a corner. A mask that consists of one large part and a few stray pixels keeps the large part only.
- It is applied to every image of the run, the start image included, and to each object separately.
- The stop condition counts the pixels that are left after the removal, and the box of the next image is taken from the cleaned mask. A stray region therefore neither enlarges the next box nor keeps an object alive.
- If every region of a mask is at or below the limit, nothing is left and the object ends on that image. A value larger than the object itself deletes the object.
- Holes inside a mask are not filled; only separate regions are deleted.
- It is part of the 3D segmentation only. "Run (current image)" and "Run (all images)" keep the masks as SAM3 returns them.
- The status bar reports how many regions were removed in the run.

Other points:

- The run covers the images that the 3D view stacks (see "Images stacked in the 3D view" below). It cannot be started when there is only one image.
- With several boxes, every object is followed and ended independently. An object has the same number (colour, pixel value in the label image) on every image.
- The box used on an image is stored with that image. Switch to the image to see it; you can correct it and run again from there.
- A run replaces the masks and the boxes of the images it goes through (also beyond the place where an object ended, up to the end of the stack in the direction of the run). If the start image gives no mask at all, the other images are left alone.
- With "Add to existing results" the masks and boxes of the other objects are kept, and a newly drawn box gets an object number that is not in use.
- "Cancel" stops the run. The results of the images processed so far are kept.
- The object is followed by nothing but "the box around the mask of the previous image". An object that moves far between images, disappears and comes back, or branches cannot be followed. Draw a box on that image and run again from there.

### NIfTI

- The volume is sliced along the third axis stored in the file. `[slice NNN]` in the image name is the index along that axis (starting at 0).
- The orientation is taken from the affine of the file, and the image is displayed as DICOM viewers do (axial: patient right on the left of the screen, anterior at the top; coronal and sagittal: head at the top). A file without a usable affine is taken as RAS+.
- NIfTI does not record the type of scanner, so the CT presets can always be chosen for NIfTI.
- The mask PNG files are 2D images in the orientation on display. Saving masks in NIfTI format is not supported.

### Images stacked in the 3D view

- A DICOM series or a NIfTI volume is on display: its slices are stacked with the pixel size and the slice distance recorded in the files.
- Any other image is on display (PNG / JPEG, a single DICOM file, ...): the images of the same size as the image on display are stacked in list order. Images of another size are left out. The distance between the images is set with "3D: image spacing" (in pixels, default 1).

The colour in the 3D view is decided by the object number. With Bounding box (number of the box) and Point (object number) the numbers correspond between slices. With Automatic and Text every slice is numbered by itself, so they do not correspond; use "3D: show all objects as one" in that case.

## Tests

```
python -m pip install pytest
python -m pytest
```

The code that calls SAM3 is run with very small models with random weights (the real SAM3 classes of transformers). This checks the shapes of the inputs and outputs and that the prompts arrive; it does not check the quality of the segmentation.

The hand-over of the boxes, the stop condition and the removal of small regions of the 3D segmentation are checked with a stand-in for SAM3 ("the bright pixels inside the box are the mask", optionally with a small stray region added to every mask).

## Not verified

The application was developed on Linux. The following has not been checked:

- Operation, accuracy, run time and memory use with the real weights of `facebook/sam3`
- How well the 3D segmentation follows an object with the real SAM3 on real CT data (over how many images, and which Box margin, region size and stop area are suitable). The defaults of 5 px / 20 px / 50 px are provisional
- The orientation of NIfTI files made from real scans (the tests use synthetic files written with nibabel only)
- Operation on Windows (including `setup.bat` / `run.bat`)
- Operation on a GPU (CUDA build of PyTorch)
