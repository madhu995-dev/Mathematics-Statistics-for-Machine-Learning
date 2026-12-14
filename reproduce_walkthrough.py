"""
Reproduction folder for the Week 2 walkthrough.
This reuses the sample paired inputs shown in the assignment instructions.
If Sheet 3 contains different exact values, replace the two arrays below.
"""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("Walkthrough reproduction")
print("Study hours:", study_hours)
print("Quiz marks :", quiz_marks)
print("Mean study hours:", np.mean(study_hours))
print("Median study hours:", np.median(study_hours))
print("Population variance:", np.var(study_hours, ddof=0))
print("Sample variance:", np.var(study_hours, ddof=1))
print("Dot product:", np.dot(study_hours, quiz_marks))
print("Sample covariance:", np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
print("Correlation:", np.corrcoef(study_hours, quiz_marks)[0, 1])
