# Contributing

Thank you for your interest in the CNN vs Transfer Learning Emotion Recognition project.

This repository contains an independent data science research project comparing custom convolutional neural networks (CNNs) with pretrained transfer-learning architectures using the FER2013 facial expression dataset.

Contributions that improve the documentation, clarify the methodology, resolve reproducibility problems or correct errors are welcome. As this is a research project, changes that could affect experimental results or their interpretation should be discussed before implementation.

## Before contributing

Please read the [README](README.md) before submitting an issue or pull request. It describes the research, dataset, results, limitations, licensing and the steps required to reproduce the experiments.

In particular, please be aware that the GitHub repository and Docker/Jupyter working environment deliberately use different directory structures. The two layouts should not be treated as interchangeable.

## Types of contributions

The following contributions are particularly useful:

- **Documentation corrections:** clarifications, typographical corrections and improvements to the README or setup instructions.
- **Reproducibility reports:** problems following the documented Docker/Jupyter setup, preparing the dataset or running the environment check.
- **Bug reports:** errors in the supporting project files or problems that prevent the documented workflow from working as expected.
- **Citation and attribution corrections:** improvements to references, dataset attribution or third-party acknowledgements.
- **Suggestions:** carefully explained proposals for improving the project's documentation, organisation or experimental approach.

Changes to model architectures, data preparation, training strategies, evaluation methods or experimental configurations can affect the comparability of the reported results. Please open an issue to discuss these changes before submitting a pull request.

## Project structure and working environment

The GitHub repository and Docker/Jupyter working environment have different layouts.

In the GitHub repository:

- Jupyter notebooks are stored in `notebooks/`.
- Supporting Python files are stored in `src/`.
- The environment checker is stored in `scripts/check_environment.py`.
- Dataset files and trained model files are excluded from version control.

In the Docker/Jupyter working environment:

- The notebooks are placed directly in the root of `/workspace`.
- Supporting Python files are placed in `/workspace/src/`.
- The FER2013 dataset is placed in `/workspace/data/`.
- `check_environment.py` is made available in `/workspace` and run before the other project files are added.
- The environment checker creates the required working directories and tests TensorFlow GPU execution, falling back to CPU execution if necessary.

Please consult the README's **Docker/Jupyter working environment** and **Reproducibility** sections before reporting a path or setup problem.

## Dataset and generated files

The FER2013 dataset is not included in this repository. The `fer2013.csv` file used in the project was obtained from the [FER 2013 dataset on Kaggle](https://www.kaggle.com/datasets/muhammadahmed3092/fer-2013).

Please do not submit:

- The original `fer2013.csv` dataset.
- Generated training, validation or testing CSV files.
- Large trained-model files, checkpoints or weight files.
- Other large generated outputs that are not necessary to explain a proposed change.

These files are excluded from version control. Anyone reproducing the experiments should obtain the dataset and prepare the Docker/Jupyter working environment as described in the README.

## Reporting a problem

For a problem with the documented setup, environment, notebooks or reproducibility, please open a GitHub issue using the **Bug report / reproducibility issue** template.

Include enough detail for the problem to be understood and, where possible, reproduced. Relevant information includes:

- The notebook, script or file involved.
- The steps taken before the problem occurred.
- The operating system and Docker environment.
- The NVIDIA TensorFlow container version and relevant TensorFlow version.
- Whether the GPU test succeeded, or whether execution fell back to the CPU.
- The complete error message or traceback, with any sensitive information removed.

Please do not include passwords, access tokens, private credentials or other sensitive information in an issue.

For substantial proposed changes, open an issue first so that the scope and effect on the existing project can be discussed.

## Pull requests

Pull requests should be focused, clearly explained and relevant to the project.

Before submitting a pull request:

1. Check whether an existing issue or pull request already addresses the same matter.
2. Explain the problem being addressed and why the change is useful.
3. Describe the files and sections affected.
4. State what checks or testing you performed. Do not claim that something was tested if it was not.
5. Update relevant documentation where necessary.
6. Check that no dataset files, trained weights, checkpoints or unnecessary generated files have been included.
7. Check that the proposed changes respect the project's licensing and third-party attribution requirements.

For changes that affect experimental methodology or reported results, explain the effect on the existing comparisons. Any newly reported results should be clearly distinguished from the results already documented in the project.

Documentation-only corrections generally do not need to be discussed in advance, provided they do not change the meaning of the research or its findings.

## Licensing and attribution

The repository uses two licences for different types of original project material:

- **MIT License:** original software and code, including Python source files, scripts and notebook code.
- **Creative Commons Attribution 4.0 International (CC BY 4.0):** original written and visual material, including project documentation and original figures.

Please ensure that any contribution is material you have the right to submit under the applicable licence.

The project licences do not apply to the FER2013 dataset, pretrained third-party model weights, third-party images or other material belonging to their respective owners. Such material remains subject to its own terms and conditions.

If a contribution includes third-party material, identify its source and applicable licence or permissions.

## Citation

If you use or refer to this project in research or other work, please follow the citation information in [`CITATION.cff`](CITATION.cff).

Thank you for helping improve the clarity, reliability and reproducibility of this project.
