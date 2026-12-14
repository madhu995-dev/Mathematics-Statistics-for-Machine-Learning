# Week 2 — Mathematics & Statistics for Machine Learning
## Study-time Statistics

### Project objective
Analyze eight paired observations of daily study time and quiz marks. Calculate descriptive statistics, vector operations, covariance/correlation, compare two gradient-descent learning rates, and test an outlier and a constant vector.

### Folder structure
```text
week-02-study-time-statistics/
├── README.md
├── requirements.txt
├── src/
│   └── study_time_statistics.py
├── walkthrough_reproduction/
│   └── reproduce_walkthrough.py
├── tests/
│   └── test_statistics.py
└── outputs/
    ├── study_data.csv
    ├── results.json
    ├── loss_vs_iteration.png
    └── execution_output.txt
```

### Data and provenance
The eight paired values are the realistic sample values shown in the Week 2 assignment clarification:
- `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`

These are illustrative, self-created synthetic values, not personal student records and not an external dataset. The walkthrough reproduction uses these same supplied example values. If Sheet 3 in the course portal has different exact inputs, replace the arrays in `walkthrough_reproduction/reproduce_walkthrough.py` with those exact values before claiming an exact reproduction.

### Requirements
- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

### Run the main implementation
From the project root:
```bash
python src/study_time_statistics.py
```
The script prints calculations and writes the CSV, JSON summary, and loss graph into `outputs/`.

### Reproduce the walkthrough separately
```bash
python walkthrough_reproduction/reproduce_walkthrough.py
```

### Run tests
```bash
python -m unittest discover -s tests -v
```

### Calculation conventions
- Mean and median use NumPy.
- Population variance and standard deviation use `ddof=0` (divide by N).
- Sample variance and standard deviation use `ddof=1` (divide by N−1).
- Covariance is reported as sample covariance (`ddof=1`).
- Pearson correlation is undefined when either vector has zero standard deviation; the implementation returns `None` rather than dividing by zero.
- Dot product is the sum of element-wise products of the paired vectors.

### Gradient descent method
A simple linear model is fitted: `prediction = w*z + b`, where `z` is the standardized study-hour feature. The feature is standardized so that learning rates 0.01 and 0.1 can be compared without the raw feature scale causing avoidable instability. The loss is mean squared error (MSE), and batch gradient descent updates both `w` and `b` for 1,000 iterations. The graph `outputs/loss_vs_iteration.png` compares the loss curves.

### Key observations
1. The sample data has a positive relationship: larger study-hour values generally pair with larger quiz marks. Correlation describes association; it does not prove that study time caused the marks.
2. Replacing the last study-hour value from 5.0 to 25.0 is an outlier experiment. The mean and variance are sensitive to this extreme value; the median is more resistant.
3. A constant vector has zero variance and zero standard deviation. Pearson correlation with it is undefined, so the program handles this case explicitly.
4. Compare the final MSE values and the loss graph to see which learning rate converges faster for this implementation.

### Limitations
- The dataset contains only eight synthetic observations.
- The values are illustrative and do not establish a real-world causal relationship.
- A simple linear model may not describe all study-performance patterns.
- The walkthrough reproduction is exact only if the course Sheet 3 uses the same inputs.

### Submission checklist
- [ ] Upload this complete folder to a public or accessible GitHub repository.
- [ ] Confirm the README and source files are visible.
- [ ] Include `outputs/loss_vs_iteration.png` and the generated output files.
- [ ] Paste the GitHub repository URL into the Week 2 submission form.
- [ ] Use the project title: **Mathematics & Statistics for Machine Learning — Study-time Statistics**.
