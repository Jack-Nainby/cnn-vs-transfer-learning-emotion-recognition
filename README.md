# CNN-vs-transfer-learning-emotion-recognition

## Overview

This project investigates facial expression classification using the FER2013 dataset. It compares custom convolutional neural network (CNN) architectures with established transfer-learning models, examining how architectural design choices and training strategies influence classification performance.

Originally developed from work undertaken during my Open University studies, this independent project extends the investigation into a comparative evaluation of custom CNN architectures, pretrained models, training strategies and performance measures.

The experiments consider not only overall classification accuracy, but also class-level performance, the effects of class imbalance and computational requirements.

## Research Aim

The aim of this project is to evaluate how architectural design choices and selected training strategies influence the predictive performance and computational efficiency of deep-learning models for facial expression classification.

The investigation addresses the following research question:

> How do architectural design choices and training strategies influence the performance of deep-learning models for facial expression classification on the FER2013 dataset?

## Dataset

This project uses the FER2013 (Facial Expression Recognition 2013) dataset, originally released through the Kaggle *Challenges in Representation Learning: Facial Expression Recognition Challenge*.

The dataset contains 35,887 grayscale facial images, each measuring 48 × 48 pixels, labelled across seven expression categories:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

The original dataset partitions were retained:

| Partition | Images | Project use |
|---|---:|---|
| Training | 28,709 | Model training |
| PublicTest | 3,589 | Validation |
| PrivateTest | 3,589 | Testing |

The dataset has an uneven class distribution, with Disgust substantially underrepresented compared with categories such as Happy. This makes class-level evaluation particularly important.

### Dataset source and citation

The `fer2013.csv` file used in this project was obtained from the following Kaggle dataset:

[FER 2013 – Kaggle dataset](https://www.kaggle.com/datasets/muhammadahmed3092/fer-2013)

The original dataset is associated with the Kaggle *Challenges in Representation Learning: Facial Expression Recognition Challenge*.

The accompanying research paper is:

Goodfellow, I. J., Erhan, D., Carrier, P. L., et al. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* arXiv:1307.0414.

### Dataset availability

The FER2013 CSV files are not included in this repository. Obtain the dataset from the Kaggle source above and follow the dataset source's terms.

Only the original `fer2013.csv` file needs to be obtained. The processed training, validation and testing files are generated locally through the project's data-preparation workflow.

The locations used by the GitHub repository and the Docker/Jupyter working environment are different. The relevant paths are described separately below.

## Methodology

The investigation compared four custom CNN architectures with three pretrained transfer-learning architectures.

### Custom CNN architectures

Four custom CNN designs were evaluated, incorporating variations in:

- Convolutional depth and filter capacity
- Data augmentation
- Regularisation
- Residual connections

### Transfer-learning architectures

The following pretrained architectures were evaluated using ImageNet weights:

- VGG16
- ResNet50
- InceptionV3

Experiments investigated frozen feature extractors, partial fine-tuning and alternative classification heads.

### Training strategies

The experiments considered several approaches to model training:

- Standard categorical cross-entropy
- Class weighting
- Focal loss
- Combined class weighting and focal loss
- Data augmentation, where applicable

Transfer learning used a two-stage experimental process. Nine initial architecture and classification-head configurations were compared, with three selected configurations progressing to further training-strategy experiments.

In total, **34 model configurations** were evaluated, each with five successful runs using different random seeds.

### Evaluation

Models were assessed using a range of complementary measures:

- Accuracy
- Balanced accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Confusion matrices
- Training and evaluation time
- An investigation-specific composite ranking

Using multiple measures helped identify differences that overall accuracy alone could conceal, particularly for underrepresented emotion categories.

## Results

### Overall comparison

VGG16-based transfer-learning configurations performed most strongly in the overall comparison. VGG16 configurations occupied the first eight positions in the composite ranking, while the highest-ranked custom CNN was `CNN_Model_Residual_fnloss`, which ranked ninth.

The highest-ranked configuration overall was:

**`VGG16_Unfreeze4_Weighted`**

Its reported results included:

| Measure | Result |
|---|---:|
| Mean validation accuracy | 0.5852 |
| Mean test accuracy | 0.5596 |
| Mean balanced accuracy | 0.5540 |
| Macro precision* | 0.5488 |
| Macro recall* | 0.5846 |
| Macro F1* | 0.5579 |

*The macro-averaged classification-report measures are from the selected best run, rather than averages across the five successful runs. Accuracy and balanced accuracy are repeated-run means.*

### Key findings

- **Transfer learning:** VGG16-based configurations generally outperformed the custom CNNs and the other transfer-learning architectures under the experimental conditions.
- **Architecture matters:** The effects of architectural changes varied between models. Greater depth or filter capacity did not automatically result in better performance.
- **Class weighting:** Class weighting improved balanced accuracy and Macro F1 for the selected transfer-learning configurations, but reduced these measures for the custom CNNs.
- **Focal loss:** Its effects were mixed, and combining it with class weighting did not consistently provide additional improvements.
- **Class-level performance:** Happy and Surprise were generally recognised more successfully than Disgust and Fear. Difficulties with individual categories remained even in stronger configurations.
- **Evaluation measures:** No single model performed best across every measure, demonstrating the importance of considering aggregate and class-level performance together.
- **Computational performance:** VGG16 configurations generally offered a favourable balance between predictive performance and recorded computational time.

## Limitations

The findings should be interpreted within the scope of the experiments conducted.

- Only the FER2013 dataset was evaluated; performance on independent datasets was not established.
- The dataset contains low-resolution grayscale images and uneven class representation.
- Five successful runs provide some indication of run-to-run variability, but additional repetitions would strengthen the comparisons.
- The experimental design does not isolate every individual architectural or training-strategy effect.
- Test-derived measures contributed to model selection and the overall ranking. The test partition was not used for gradient updates, but it was not an entirely independent final assessment.
- Recorded computational times included model creation, compilation, fitting, evaluation and, where applicable, failed out-of-memory attempts and retries. Peak memory, energy consumption and inference latency were not systematically measured.

Importantly, the models classify images according to FER2013's predefined expression labels. These predictions should not be interpreted as definitive assessments of a person's actual emotional or psychological state.

## Technologies and environment

The project uses:

- Python
- TensorFlow and Keras
- NumPy
- pandas
- scikit-learn
- Matplotlib
- psutil
- JupyterLab and Jupyter Notebook
- Docker

The experiments were developed and run in a Docker-based environment using NVIDIA's TensorFlow container:

`nvcr.io/nvidia/tensorflow:25.02-tf2-py3`

The Docker image supplies TensorFlow. The repository's `requirements.txt` lists the additional Python packages required by the project, including JupyterLab, Notebook, NumPy, pandas, Matplotlib, scikit-learn and psutil.

GPU support depends on the host system, NVIDIA drivers and Docker configuration. The Docker container must be given access to the GPU. The Dockerfile starts JupyterLab on container port `8888`.

Training is resource-intensive, and execution time or results may differ on other hardware or software versions.

## GitHub repository structure

The GitHub repository is organised for version control, sharing and documentation. Its directory structure is deliberately different from the working directory used inside Docker.

The repository's visible structure is:

```text
cnn-vs-transfer-learning-emotion-recognition/
│
├── data/
│   └── processed/
│
├── notebooks/
│   ├── CNN_all.ipynb
│   ├── Transfer_part1.ipynb
│   ├── Transfer_part2.ipynb
│   └── All_Plots.ipynb
│
├── reports/
│
├── results/
│
├── scripts/
│   └── check_environment.py
│
├── src/
│
├── .gitignore
├── CITATION.cff
├── Dockerfile
├── LICENSE
├── LICENSE-CC-BY-4.0
├── README.md
└── requirements.txt
```

The main repository components are:

| Path | Contents |
|---|---|
| `data/processed/` | Repository-side location for processed data-related files. Dataset CSV files are excluded from version control. |
| `notebooks/` | The four Jupyter notebooks used for the experiments and plot generation. |
| `reports/` | Project reports and related written material. |
| `results/` | Experimental results and supporting outputs. |
| `scripts/` | Supporting scripts, including `check_environment.py`. |
| `src/` | Python source code and supporting modules. |
| `.gitignore` | Files and directories excluded from version control. |
| `CITATION.cff` | Citation metadata for the project. |
| `Dockerfile` | Docker environment definition. |
| `LICENSE` | MIT licence for original code and software. |
| `LICENSE-CC-BY-4.0` | Creative Commons Attribution 4.0 licence for original written and visual material. |
| `requirements.txt` | Additional Python package requirements. |
| `README.md` | Project overview and documentation. |

The raw FER2013 dataset, processed CSV files and trained model files are not committed to GitHub. Their absence from the repository does not mean they were not used during the experiments; they were part of the separate local working environment.

## Docker/Jupyter working environment

The Docker/Jupyter working directory is arranged specifically for running the notebooks. It is not a direct copy of the GitHub repository structure.

In this environment, the notebooks are placed directly in the root of the working directory, rather than inside a `notebooks/` folder.

The working directory is `/workspace`, with the following structure:

```text
/workspace/
│
├── confusion_matrices/
│
├── data/
│   ├── fer2013.csv
│   ├── training_data.csv
│   ├── validation_data.csv
│   └── testing_data.csv
│
├── histories/
│
├── models/
│
├── plots/
│   ├── confusion_matrices/
│   └── history/
│
├── reports/
│
├── results/
│
├── src/
│
├── CNN_all.ipynb
├── Transfer_part1.ipynb
├── Transfer_part2.ipynb
└── All_Plots.ipynb
```

The processed CSV files are generated locally from `fer2013.csv` through the data-preparation workflow. They do not need to be downloaded separately.

### Difference between the two layouts

The following table shows how the main project components are arranged:

| Component | GitHub repository | Docker/Jupyter working directory |
|---|---|---|
| Custom CNN notebook | `notebooks/CNN_all.ipynb` | `/workspace/CNN_all.ipynb` |
| Transfer-learning notebook 1 | `notebooks/Transfer_part1.ipynb` | `/workspace/Transfer_part1.ipynb` |
| Transfer-learning notebook 2 | `notebooks/Transfer_part2.ipynb` | `/workspace/Transfer_part2.ipynb` |
| Plotting notebook | `notebooks/All_Plots.ipynb` | `/workspace/All_Plots.ipynb` |
| Supporting Python code | `src/` | `/workspace/src/` |
| Dataset organisation | `data/processed/` | `/workspace/data/` |
| Reports | `reports/` | `/workspace/reports/` |
| Results | `results/` | `/workspace/results/` |
| Environment checker | `scripts/check_environment.py` | The checker must be made available inside the Docker workspace and run against `/workspace`. |

These are two different directory layouts for the same project. The paths should not be treated as interchangeable: the notebook files are at different levels, and the Docker environment stores the raw and processed dataset files directly under `data/`.

## Preparing the Docker/Jupyter working directories

The repository includes `scripts/check_environment.py`, which can be used to prepare the working directories required by the notebooks.

The script checks for the existence of the following directories and creates them if they do not already exist:

```text
confusion_matrices/
data/
histories/
models/
plots/
plots/confusion_matrices/
plots/history/
reports/
results/
src/
```

The environment checker is stored in `scripts/` in the GitHub repository. To prepare the separate Docker/Jupyter working directory, make the script available inside the Docker environment and run it with `/workspace` as the current working directory.

For example, when the script is available at the root of the Docker workspace:

```bash
cd /workspace
python check_environment.py
```

Running the script from the GitHub repository root instead will prepare directories in that repository checkout, not in a separate Docker working directory.

### GPU and CPU checks

After checking and creating the directories, `check_environment.py` tests whether TensorFlow can perform a small calculation and CNN training step.

The test follows this sequence:

1. TensorFlow first attempts to execute the test on the GPU.
2. If the GPU test succeeds, the environment check reports success.
3. If the GPU test fails, TensorFlow attempts the test on the CPU.
4. If the CPU test succeeds, the script reports a warning that GPU execution is unavailable but CPU execution works.
5. If both tests fail, the script reports an error and the environment check fails.

The script tests the ability to execute a small synthetic training task. It does not run the FER2013 experiments or benchmark the full models.

It also does not download the dataset, generate the processed CSV files, or populate the `src/` directory with project code. Those files must be made available separately.

## Reproducibility

Reproducing the experiments requires the FER2013 dataset, the supporting Python source files, the Jupyter notebooks and a compatible Docker environment.

The GitHub repository and Docker/Jupyter working environment use different directory structures. The following instructions describe how to prepare the Docker working environment in `/workspace`.

### 1. Initialise the working environment

Before adding the dataset, supporting Python files or notebooks, execute `check_environment.py` to prepare the required directories.

The script is stored in the GitHub repository under `scripts/check_environment.py`. Make a copy available in the root of the Docker working directory:

```text
/workspace/check_environment.py
```

Run it from `/workspace`:

```bash
cd /workspace
python check_environment.py
```

The script checks whether the required directories exist and creates any that are missing:

```text
/workspace/
│
├── confusion_matrices/
├── data/
├── histories/
├── models/
├── plots/
│   ├── confusion_matrices/
│   └── history/
├── reports/
├── results/
└── src/
```

After preparing the directories, the script tests TensorFlow execution:

1. It first attempts a calculation and a small CNN training step on the GPU.
2. If GPU execution succeeds, the environment check completes successfully.
3. If GPU execution fails, it attempts the same type of test on the CPU.
4. If CPU execution succeeds, it reports a warning that GPU execution is unavailable, but the environment can run on the CPU.
5. If both GPU and CPU execution fail, it reports an error and the environment check fails.

This check verifies that TensorFlow can execute a small training task. It does not run the project's full experiments or download the dataset.

### 2. Add the FER2013 dataset

After the working directories have been created, obtain `fer2013.csv` from the [FER 2013 dataset on Kaggle](https://www.kaggle.com/datasets/muhammadahmed3092/fer-2013).

Place the downloaded CSV directly inside the Docker working environment's `data/` directory:

```text
/workspace/data/fer2013.csv
```

The raw dataset is not included in the GitHub repository. It must be downloaded separately and placed in the location expected by the notebooks.

Only the original `fer2013.csv` file needs to be supplied. The processed training, validation and testing CSV files are generated locally during data preparation.

### 3. Add the supporting Python source files

The Python source files required by the notebooks are stored in the GitHub repository under `src/`.

Copy these `.py` files into the Docker working environment's `src/` directory:

```text
/workspace/src/
```

These modules contain supporting functionality used by the notebooks, including configuration, model definitions, training, evaluation and other shared operations.

The source files must be in `/workspace/src/` so that the notebooks can import them using the project's `src` package structure.

### 4. Add the Jupyter notebooks

The notebooks are stored in the GitHub repository under `notebooks/`. In the Docker/Jupyter working environment, place the notebook files directly in the root of `/workspace`, rather than inside a `notebooks/` directory.

The required notebooks are:

```text
/workspace/
│
├── CNN_all.ipynb
├── Transfer_part1.ipynb
├── Transfer_part2.ipynb
└── All_Plots.ipynb
```

At this point, the working environment should contain the dataset under `data/`, the supporting Python files under `src/`, and the notebooks directly in `/workspace`.

### 5. Prepare the processed dataset and run the notebooks

Open JupyterLab in the Docker container, with `/workspace` as the working directory.

Begin with `CNN_all.ipynb`. Its data-preparation section reads:

```text
data/fer2013.csv
```

It separates the original dataset into the predefined Training, PublicTest and PrivateTest partitions, and saves the resulting files as:

```text
data/training_data.csv
data/validation_data.csv
data/testing_data.csv
```

These processed CSV files are generated locally and do not need to be downloaded separately.

1. `CNN_all.ipynb` — custom CNN experiments.
2. `Transfer_part1.ipynb` — first-stage transfer-learning experiments.
3. `Transfer_part2.ipynb` — second-stage transfer-learning experiments.
4. `All_Plots.ipynb` — plot generation and visualisation of the experimental results.

Once all of the directories and files are correct, run the experiment's notebooks. Bear in mind that `All_Plots.ipynb` must be run last, and that `Transfer_part1.ipynb` ends by automatically starting `Transfer_part2.ipynb` - so, `Transfer_part2.ipynb` does not need to be run seperately.
Also note that `Transfer_part2.ipynb` cannot be run without the output from `Transfer_part1.ipynb`, and `All_Plots.ipynb` cannot be run without the output of all three prior notebooks.

Training is resource-intensive and may take substantially longer on different hardware. Results may also vary with software versions, hardware, random seeds and other execution details. The reported results are the outcomes of the recorded experimental runs, not guaranteed results from every rerun.

## Further work

Potential extensions include:

- Evaluating selected models on independent facial-expression datasets.
- Investigating alternative pretrained architectures and training strategies.
- Examining class-balanced sampling and alternative loss functions.
- Increasing the number of independent experimental runs.
- Separating training, evaluation and inference costs in computational comparisons.
- Investigating the generalisability of models under different image and recording conditions.

## Citation

Citation metadata is provided in `CITATION.cff`.

If you use this project, its code or its report, please cite the repository using the information in that file.

## Author

Independent data science project developed from work originally undertaken during BSc Data Science studies with The Open University.

## Licensing

The original code in this repository, including Python source files, scripts and notebook code, is licensed under the MIT License. See [LICENSE](LICENSE).

The original written and visual materials created for this project, including this README, the technical report and original figures, are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0). See [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0).

These licences apply only to material created by the project author. They do not apply to the FER2013 dataset, third-party materials, pretrained model weights or third-party software dependencies. Those materials remain subject to their respective owners' terms and licences.
