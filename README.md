# Image Detector

Command-line tools for finding objects in photos with
[ImageAI](https://github.com/OlafenwaMoses/ImageAI)'s pre-trained
**RetinaNet** detector (a ResNet-50 backbone, trained on the 80 COCO object
classes). It draws boxes on an image, runs on a whole folder, writes JSON
reports, summarises a report, and compares the objects found in two images.

The first version (September 2024) was `detection.py` on a single image.
Batch detection, JSON reports, statistics, image comparison and the `cli.py`
entry point were added in April 2026.

`TODO(you):` add one example output image (input next to the boxed result).

## Setup

```bash
pip install -r requirements.txt
```

Download the model weights, `resnet50_coco_best_v2.0.1.h5`, from
[this Google Drive link](https://drive.google.com/file/d/1olD0BRJl1JLtdU-z5QWk2Ki2c-HHri-R/view?usp=sharing)
and put the file in the project folder. It is not in the repo.

> **Check before relying on this:** `requirements.txt` pins `imageai==3.0.3`.
> ImageAI 3.x moved to PyTorch and its own `.pt` model files, while
> `resnet50_coco_best_v2.0.1.h5` is the Keras/TensorFlow file from ImageAI 2.x.
> `TODO(you):` confirm which ImageAI version you ran this with, and fix either
> the pin or the model file so a fresh install works.

## Commands

Every tool can be run directly or through `cli.py`:

| Task | Command |
|---|---|
| One image → boxed image | `python cli.py detect --input im.jpeg --output result.jpg` |
| Folder → boxed images (`<name>_detected.jpg`) | `python cli.py batch --input-dir ./images --output-dir ./output` |
| Image or folder → JSON report | `python cli.py report --input ./images --output report.json` |
| Report → counts and average confidence per object | `python cli.py stats --input report.json` |
| Compare two images | `python cli.py compare --image1 a.jpg --image2 b.jpg` |

Common options: `--model` (path to the weights) and `--confidence` (minimum
percentage, default **30**). Folders accept `.jpg .jpeg .png .bmp .tiff .webp`.

The direct scripts are `detection.py`, `batch_detection.py`, `report.py`,
`stats.py` and `compare_cli.py`. (`compare.py` holds the comparison
function and has no command line of its own.)

### Report format

```json
{
  "im.jpeg": [
    {"name": "person", "confidence": 92.45},
    {"name": "dog", "confidence": 78.12}
  ]
}
```

(Example values, to show the format.)

### Comparing two images

`compare_images()` returns the objects and counts in each image, the classes
found in both, the classes found in only one, and a similarity score:

```
similarity = classes in both images / classes in either image
```

This is the Jaccard index over class names. It ignores how many of each
object there are: an image with one person and an image with ten people and
a dog score 0.5.

## Why 30% confidence

`TODO(you):` the default threshold is 30%. Did you choose it by trying
values on your images, or keep ImageAI's example value? Lower finds more
objects but adds false boxes; higher misses small or partly hidden objects.

## Known limits

- **The model is loaded again for every image.** `detect()` builds and loads
  the detector each time it is called, so batch, report and compare runs
  spend most of their time reloading the same weights. Loading once and
  passing the detector in would fix it.
- Only the 80 COCO classes can be detected.
- The report and compare tools write a temporary boxed image for each input
  (ImageAI's call needs an output path) and delete it afterwards.

`TODO(you):` if you used AI coding assistants on this (for example for the
April 2026 additions), add the line "Built with help from AI coding assistants."

## Credits

- [ImageAI](https://github.com/OlafenwaMoses/ImageAI) for the detection library
  and pre-trained weights.
- [COCO](https://cocodataset.org) for the dataset the model was trained on.
