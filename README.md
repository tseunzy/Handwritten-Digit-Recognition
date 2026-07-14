# MNIST Handwritten Digit Recognition

This project is a Jupyter notebook workflow for training and evaluating a deep neural network on the MNIST handwritten digit dataset. It includes data inspection, preprocessing, model training, evaluation, visualization, and model saving/loading.

## Project Contents

- `mnit.ipynb` - main notebook with the full training and evaluation pipeline
- `mnist_her.keras` - saved Keras model artifact produced by the notebook

## What the Notebook Does

The notebook walks through the full machine learning workflow:

1. Checks the TensorFlow installation and GPU availability.
2. Loads the MNIST dataset.
3. Visualizes sample digits from the training set.
4. Flattens and normalizes image data.
5. Trains a baseline dense neural network.
6. Trains an improved model using He initialization.
7. Evaluates the model on the test set.
8. Plots training and validation loss curves.
9. Generates predictions and displays sample results.
10. Builds a confusion matrix and classification report.
11. Reviews misclassified samples.
12. Saves and reloads the trained model.

## Results

The recorded results were approximately:

| Model                | Final Training Accuracy | Final Validation Accuracy |       Test Accuracy |
| -------------------- | ----------------------: | ------------------------: | ------------------: |
| Baseline model       |                  99.40% |                    97.50% |              97.67% |
| He-initialized model |                  99.51% |                    97.74% | approximately 97.7% |

The He-initialized model achieved a small improvement in final validation accuracy while producing test performance similar to the baseline model.

The final prediction analysis produced:

```text
Correct predictions:   9,774
Incorrect predictions: 226
Total test images:     10,000
```

The classification report produced a weighted F1-score of approximately 0.9774.

## Model Evaluation

The model was evaluated using:

* Test loss
* Test accuracy
* Precision
* Recall
* F1-score
* Confusion matrix
* Correct and incorrect prediction counts
* Visual inspection of misclassified samples

The confusion matrix showed strong performance across all 10 digit classes.

The error analysis also revealed that many mistakes occurred on digits with ambiguous or unusual handwriting styles.

## Requirements

You will need a Python environment with the following packages:

- TensorFlow
- NumPy
- Matplotlib
- scikit-learn

The notebook also assumes Jupyter support for running `.ipynb` files.

## How to Run

1. Open `mnit.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run the cells from top to bottom.
3. Review the printed metrics, plots, and misclassification analysis.
4. The trained model will be saved as `mnist_her.keras`.

## Model Output

The notebook compares a baseline model with a He-initialized model and then evaluates the final model on the test set. It also reloads the saved `.keras` file to confirm that the serialized model can be restored and evaluated successfully.

## Notes

- The dataset comes from `tensorflow.keras.datasets.mnist`.
- The images are flattened into 784 features before training the dense network.
- Pixel values are normalized to the range 0 to 1.

## Possible Next Steps

- Add dropout or L2 regularization.
- Try a convolutional neural network for better accuracy.
- Track training metrics with early stopping.
- Export a notebook summary or final report.