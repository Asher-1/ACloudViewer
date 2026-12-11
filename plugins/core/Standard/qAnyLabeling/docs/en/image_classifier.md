# Overview

The X-AnyLabeling Image Classifier is a dedicated annotation window for multi-class (single-label) and multi-label classification. It supports label management, AI-assisted classification for individual images or batches, dataset statistics, keyboard navigation, and category-based image export.

<video src="https://github.com/user-attachments/assets/0652adfb-48a4-4219-9b18-16ff5ce31be0" width="100%" controls>
</video>

# Getting Started

To open the Image Classifier window, first load an image directory in the main window, then click the Image Classifier icon in the left toolbar, or use the shortcut  `Ctrl+3` (Windows/Linux) / `⌘+3` (macOS).

> [!NOTE]
> The main window will be automatically hidden when opening the Image Classifier window. If the taskbar icon disappears after minimizing, use `Alt` + `Tab` (Windows) or `⌘` + `Tab` (macOS) to switch back to the window. The main window will reappear after closing the classifier window.

# Tutorial

The Image Classifier features a dual-panel design with the image preview area on the left and the annotation control panel on the right.

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/entire_panel.png" width="100%" />

## Left Panel - Image Preview Area

- **Filename and Progress Indicator**: Displays the current image filename and its position in the dataset (for example, `husky.png (1/3)`).
- **Image Preview Area**: Centers the image with adaptive scaling. When labels are selected, the label text appears in real-time at the top-right corner of the preview area for quick verification.

> [!TIP]
> ✅ indicates an annotated image; ❌ indicates an unannotated image.

## Right Panel - Annotation Control Area

- **Function Components**:

| Button | Description |
|--------|-------------|
| Export | Export classified images into category-specific folders (MultiClass mode only) |
| MultiClass | Multi-class classification mode, only one label per image |
| MultiLabel | Multi-label classification mode, multiple labels per image |
| AutoRun | Use AI models to automatically classify all images in batch |
| MultiTask | Assign multiple attributes to each existing object (object-level, replaces the category list while active) |

> [!NOTE]
> - MultiClass mode: Suitable for mutually exclusive classification tasks, such as animal species recognition (one image can only be one species)
> - MultiLabel mode: Suitable for multi-attribute annotation tasks, such as image tagging (one image can have multiple attributes)
> - After switching from MultiLabel to MultiClass, review existing multilabel annotations image by image and select the category to keep. Switching modes does not automatically clean up annotations across all images.

Classification edits follow the main window's autosave setting. If autosave is disabled, close the classifier and return to the main window to save the current changes before exporting. Export reads saved annotation files and copies classified images into category-specific folders, leaving the original images unchanged:

```bash
classified/
├── husky/
│   ├── husky_playing.jpg
│   └── husky_sleeping.jpg
├── psyduck/
│   ├── psyduck_swimming.png
│   └── psyduck_standing.png
└── ragdoll/
    ├── ragdoll_grooming.jpg
    └── ragdoll_sitting.jpg
```

- **Annotation Components**:

The right center panel contains the title and the following 5 annotation components.

Use the category search box for case-insensitive keyword matching. Separate multiple keywords with spaces; category names must contain all keywords. Searching only filters the displayed categories and preserves selections. Clear the search to restore the full list. The search and action row stays fixed while the category list scrolls.

### AI Assistance

#### Image Classification Models

Run single-image or batch pre-annotation with image classification model in the main window, then open the Image Classifier to review and correct the predictions. See the [image classification example](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/examples/classification/image-level/README.md#model-assisted-classification) for supported models and the workflow.

#### Vision Language Models

Before using AI assistance, configure a model as described in the [Chatbot guide](./chatbot.md).

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/vqa/chatbot.png" width="100%" />

Once configured, click the magic-wand icon on the right side of the annotation area to open the AI dialog.

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/assistance.png" width="100%" />

The software includes a built-in standard prompt template that automatically adjusts based on the current mode (MultiClass or MultiLabel). You can use it directly or customize according to your specific requirements.

**MultiClass Mode Example:**

```prompt
@image
You are an expert image classifier. Your task is to perform multi-class classification.

Task Definition: Analyze the given image and classify it based on the provided categories.

Available Categories: ["husky", "psyduck", "ragdoll"]

Instructions:
1. Carefully examine the image and identify the main subject and their activity
2. Be precise - only select categories that clearly match what you observe

Return your result in strict JSON format:
{"husky": false, "psyduck": false, "ragdoll": false}

Set exactly ONE category to 'true' that best matches the image, keep all others as 'false'.
```

**MultiLabel Mode Example:**

```prompt
@image
You are an expert image classifier. Your task is to perform multi-label classification.

Task Definition: Analyze the given image and classify it based on the provided categories.

Available Categories: ["outdoor", "sunny", "people", "building"]

Instructions:
1. Carefully examine the image and identify the main subject and their activity
2. Be precise - only select categories that clearly match what you observe

Return your result in strict JSON format:
{"outdoor": false, "sunny": false, "people": false, "building": false}

Set ALL applicable categories to 'true', keep non-applicable ones as 'false'.
```

> For advanced usage of the intelligent dialog, including special references and template library settings, please refer to the [VQA Annotation Documentation](./vqa.md).

### Object-level MultiTask

Annotate or load objects in the main window, select **MultiTask**, and use the **Attributes...** button beside the object selector to load an [attributes JSON file](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/examples/classification/shape-level/attributes.json). Configuration keys must match object labels; `__widget_types__` selects dropdowns, radio buttons, text inputs or `group_id` selectors. For example:

```json
{
  "vehicle": {
    "bodyColor": ["red", "white", "blue"],
    "vehicleType": ["SUV", "sedan", "truck"]
  }
}
```

Select an object from the dropdown or click its outline in the preview; click empty preview space or select **All objects** to return to the whole image. The form below the selector edits the attributes of the selected object directly (changes follow the main window's undo history and autosave setting). Dropdown attributes carry a **Search options...** box in their title row that filters the option list while you type. Use the arrow buttons or `Shift+A` / `Shift+D` to step to the previous / next object; the preview follows the selection. While MultiTask is active the category search, the category list, Export and the classification shortcuts are hidden or disabled.

In MultiTask mode the title row adds four toggle buttons: **Show Labels** (category tags while all objects are shown), **Mask Background** (black outside the selected object), **Fit Window** (`Ctrl+F`, whole image) and **Fit Width** (`Ctrl+Shift+F`, image fills the preview width). Scroll the mouse wheel to zoom around the cursor, drag to pan, click an outline to select it and double-click to select and zoom to it.

**AI Assistant** on the object row processes the selected object with the configured vision-language model: it sends a crop of the object expanded by a margin of 10% of its longest side (the longest side counting as at least 20 px), the object category and the attribute schema, and writes back only values that match the schema (choice attributes must equal a listed option; `group_id` is never inferred). With **All objects** selected it processes every object of the current image that has configured attributes. Results that cannot be applied are reported as skipped attributes in the status line.

### Run a Batch

**AutoRun** first opens the image range dialog: an inclusive first/last image pair that defaults to the current image through the last one. The AI panel then lets you pick a model, edit the prompt and set 1–8 concurrent requests (default 2). MultiClass / MultiLabel processes whole images; in MultiTask mode AutoRun processes the configured objects of the images in the range, reading other images from their saved annotation files. A warning asks to confirm that AI results overwrite existing values; select **Don't show again** to skip it for that mode.

The progress dialog can be cancelled and reports completed, skipped and failed items (`Completed / Skipped / Failed`, plus the first five failures). A batch result is only written when it is a complete, valid result: classification results must contain exactly the configured categories (one `true` in MultiClass mode), MultiTask results must match the attribute schema, and an object or annotation file that changed during processing is reported as failed instead of overwritten (other images are compared byte-for-byte against the copy read when the batch started). A reviewed image whose classification changed returns to unchecked. After a successful MultiTask batch the first object of the current image is selected.

### Add Labels

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/add_label.png" width="100%" />

The software provides two methods for adding labels:

1. **Manual Input**: Suitable for small numbers of labels. Enter label names directly in the text field, one per line. Label names must be unique.
2. **File Import**: Suitable for large numbers of labels. Prepare a [classes.txt](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/classes.txt) file in advance (one label per line) and import it using the upload button on the left. The file content will be automatically parsed into the text field.

After confirming the label list is correct, click the Add button to complete the label addition.

> [!NOTE]
> This interface only supports adding new labels, not modifying existing ones. To edit or delete existing labels, please refer to the following sections.

### Delete Labels

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/delete_label.png" width="100%" />

The delete labels component allows you to remove existing labels. Select one or more labels by clicking (selected labels will be highlighted), then click the delete button. After confirming in the confirmation dialog, the system will automatically traverse all label files in the current task and remove all content related to the selected labels.

### Edit Labels

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/edit_label.png" width="100%" />

The label editing component displays labels in table format, with current labels shown in the left column (read-only) and editable new label names in the right column. To modify a label, double-click the right cell to enter edit mode and input the new label name. After completing all modifications, click the Save button to apply the changes.

### Dataset Statistics

<img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/image_classifier/dataset_statistics.png" width="100%" />

The dataset statistics component provides statistical information about the current task's dataset, including:

1. **Overall Statistics**: Shows total samples, annotated count, and unannotated count in the dataset.
2. **Label Distribution**: Displays the usage frequency and percentage of each label in a horizontal bar chart format. Different colors distinguish different labels, with specific counts and percentages shown after each label.

- **Navigation Components**

Users can manually click the left/right arrows to switch between previous/next images, or use the page number input box to jump to a specific image. Additionally, the following keyboard shortcuts are available for quick image navigation:

| Shortcut | Function |
|----------|----------|
| A | Previous image |
| D | Next image |
| Ctrl+A or ⌘+A | Previous unlabeled image |
| Ctrl+D or ⌘+D | Next unlabeled image |
| 0–9 | Select or deselect categories numbered 0–9 in the original category list |
| Shift+A / Shift+D | Previous / next object (MultiTask mode) |
| Ctrl+F / Ctrl+Shift+F | Fit window / fit width (MultiTask mode, follows the configured shortcuts) |

# Data Format

The Image Classifier's annotation information is stored in the `flags` field of X-AnyLabeling label files. For details, please refer to the [User Guide - 1.4 Saving Label Data](./user_guide.md#14-saving-label-data) section.

```json
{
  "version": "4.0.0",
  "flags": {
    "husky": true,
    "psyduck": false,
    "ragdoll": false
  },
  "shapes": [],
  "imagePath": "husky.png",
  "imageData": null,
  "imageHeight": 200,
  "imageWidth": 200,
  "description": ""
}
```
