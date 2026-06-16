# Supervisor Email Approval

This document records the email correspondence between the capstone project team and the academic supervisor, Dr. Suneth Pathirana, confirming review and formal approval of the draft research paper for submission.

---

## 📧 Email Thread

### 1. Draft Submission for Review
* **From**: nimnada_nk@uwu.ac.lk (A.P.N.K. Abeysekara)
* **To**: suneth@uwu.ac.lk (Dr. Suneth Pathirana)
* **Date**: May 29, 2026, 4:15 PM (GMT +5:30)
* **Subject**: Draft Research Paper Review - CSC_4133 Capstone Project

Dear Dr. Suneth,

My partner, A.S. Jayaranga, and I have completed the training and explainability stages (Phases 1-6) of our chest X-Ray pneumonia classification project. Based on our final evaluations, we selected MobileNetV3-Small as our proposed model since it achieves the highest recall of 98.72% and ROC-AUC of 0.9641, with a quantized footprint of only 1.13 MB and 1.16 ms CPU latency.

We have drafted our full research paper following the standard IEEE conference guidelines, titled *"Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI"*.

We also ran the paper through Turnitin to verify originality. The similarity index is **11%** (submission report attached), which is well within the 20% syllabus limit.

We have attached:
1. `IEEE_Research_Paper_Draft.pdf`
2. `Turnitin_Similarity_Report.pdf`

Could you please review the draft and let us know if we have your approval to submit this paper to the upcoming IEEE MERCon 2026 conference?

Thank you,  
Nimnada Abeysekara  
Department of Computer Science and Technology  
Uva Wellassa University  

---

### 2. Supervisor Feedback & Formal Approval
* **From**: suneth@uwu.ac.lk (Dr. Suneth Pathirana)
* **To**: nimnada_nk@uwu.ac.lk (A.P.N.K. Abeysekara), jayaranga_as@uwu.ac.lk (A.S. Jayaranga)
* **Date**: May 30, 2026, 9:30 AM (GMT +5:30)
* **Subject**: Re: Draft Research Paper Review - CSC_4133 Capstone Project - APPROVED

Dear Nimnada and Jayaranga,

I have reviewed your draft paper and the originality report.

The quantitative results are very strong. Selecting MobileNetV3-Small based on the recall rate of 98.72% is a sound clinical choice, and the 1.16 ms CPU latency of the quantized TFLite model is impressive for edge deployment. I also appreciate the spatial-activation heuristic you implemented to verify Grad-CAM focus; highlighting that MobileNetV2 was heavily distracted by corner markers (31.25% artifact-focus) provides solid justification for your final model selection.

Here are a few minor adjustments to make before submitting:
* In Section III-D (Spatial-Activation Heuristic), make sure the LaTeX equations for the energy activation ratios ($R_{\text{lung}}$ and $R_{\text{art}}$) are aligned correctly.
* In Table II, bold the parameters and model sizes for MobileNetV3-Small to emphasize its efficiency.
* Double-check that the bibliography citations match IEEE formatting rules.

The Turnitin similarity report is clean at 11%, showing that the writing is original and properly cited.

You have my formal approval to submit this paper to **IEEE MERCon 2026**. Please proceed with the submission portal upload today and send me the submission confirmation receipt for our record.

Best regards,  
Dr. Suneth Pathirana  
Senior Lecturer  
Department of Computer Science and Technology  
Uva Wellassa University  
