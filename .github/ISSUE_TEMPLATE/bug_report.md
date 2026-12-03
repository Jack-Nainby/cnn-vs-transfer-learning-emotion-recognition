---
name: Bug report / reproducibility issue
about: Report a problem with the project setup, environment, notebooks or reproducibility
title: "[Bug] "
---

## Problem description

Please describe the problem you encountered.

What were you trying to do, and what happened?

## Where did the problem occur?

Select the most relevant area:

- [ ] Docker or Jupyter environment setup
- [ ] `check_environment.py`
- [ ] Dataset download or preparation
- [ ] Importing or accessing files in `src/`
- [ ] Running `CNN_all.ipynb`
- [ ] Running `Transfer_part1.ipynb` or `Transfer_part2.ipynb`
- [ ] Running `All_Plots.ipynb`
- [ ] Other (please specify)

**Relevant file, notebook, cell or setup step:**

## Steps to reproduce

Please provide the steps that led to the problem, in the order you performed them.

1.
2.
3.

## Expected behaviour

What did you expect to happen?

## Actual behaviour

What happened instead?

Include any relevant error messages or unexpected output below.

## Environment information

**Operating system:**

**Docker environment:** (if applicable)

**NVIDIA TensorFlow container version:**

**TensorFlow version:** (if known)

**Python version:** (if known)

**GPU model:** (if applicable)

**NVIDIA driver version:** (if known)

## GPU / CPU environment check

What was the outcome of running `check_environment.py`?

- [ ] GPU test succeeded.
- [ ] GPU test failed, but CPU test succeeded.
- [ ] Both GPU and CPU tests failed.
- [ ] I did not run the environment check.
- [ ] Not applicable.

If available, include the relevant output from the environment check.

## Dataset and file setup

**Was `fer2013.csv` present in `/workspace/data/`?**

- [ ] Yes
- [ ] No
- [ ] Not applicable

**Had the processed dataset files been generated?**

- [ ] Yes
- [ ] No
- [ ] Not applicable

**Were the supporting Python files available in `/workspace/src/`?**

- [ ] Yes
- [ ] No
- [ ] Not applicable

Please describe any relevant differences between the documented GitHub and Docker/Jupyter directory layouts.

## Error messages or logs

If applicable, paste the complete relevant error message or traceback.

```text
Paste error output here.
```

Remove any private credentials, access tokens or other sensitive information before submitting.

## Additional information

Include any other information, screenshots or context that might help explain or reproduce the problem.

Please do not attach the FER2013 dataset, processed dataset files, large model weights or checkpoints.
