# Investigating the Internal Representations of Large Language Models for Uncertainty Estimation and Factual Error Detection

**Student:** Batraz Dzesov · **Supervisor:** Alexei Kornaev

## Abstract

Large Language Models (LLMs) are increasingly used for question answering, information retrieval, and decision support, but they can generate factually incorrect answers, often called hallucinations. These errors may be expressed confidently, making it difficult for users to distinguish reliable answers from incorrect ones. Output-level signals such as token probabilities or answer consistency do not fully capture the semantic information encoded in a model's internal representations. This thesis reproduces and extends the INSIDE framework, which uses hidden states and the EigenScore metric for hallucination detection. The primary extension is a layer-wise analysis aimed at identifying the earliest transformer layer whose internal representations provide a reliable signal for detecting factual errors. The study also compares internal-state-based scores with selected output-level uncertainty measures and examines robustness to the number of sampled responses and evaluation data size. The expected contribution is an empirical, reproducible baseline and a systematic analysis of how early a future hallucination can be detected from internal representations.

## 1 Introduction

LLMs have become a core technology for question answering, information retrieval, and decision support. Despite strong performance, they remain prone to factual errors. A major challenge is that such errors can be stated fluently and confidently, so users cannot easily tell whether an answer is trustworthy.

A common approach to uncertainty estimation relies on output-level signals, such as token probabilities or the consistency of multiple generated answers. However, these signals may not fully capture the semantic information contained in the internal hidden states of a language model.

Chen et al. [1] introduced INSIDE, a framework for hallucination detection that uses the internal hidden states of LLMs. Its EigenScore metric estimates the semantic diversity of multiple generated responses through the covariance structure of their representations. The paper also investigates feature clipping as a way to improve the detection of overconfident hallucinations. INSIDE was published at ICLR 2024 and provides an official implementation.

Building on this work, this thesis will reproduce a selected part of the INSIDE framework and investigate how the choice of transformer layer affects factual error detection. The main focus is to determine the earliest layer at which internal representations provide a reliable signal for predicting factual errors. The goal is to evaluate the method under a controlled experimental setup and to clarify the relationship between internal representations, model uncertainty, and factual correctness.

## 2 Novelty and Contributions

This project is a reproduction-based bachelor's thesis with one primary extension. It will contribute in several ways:

- **Reproducible baseline.** A documented implementation and evaluation of the core EigenScore-based hallucination detection pipeline on a controlled question-answering setup.
- **Earliest-layer analysis.** A systematic layer-wise evaluation that identifies the earliest transformer layer whose internal representations can reliably separate factual from incorrect answers. This is the primary extension of the thesis.
- **Comparative evaluation.** An assessment of whether internal-state-based signals provide advantages or complementary information compared with selected output-level uncertainty measures, such as token-level entropy, sequence log-probability, and self-consistency.
- **Robustness analysis.** An examination of how detection performance depends on the number of sampled responses, generation settings, and the amount of evaluation data.

The contributions are intended to be empirical rather than to claim a fundamentally new hallucination detection algorithm. The project may also identify limitations of INSIDE, such as sensitivity to sampling parameters, computational cost, or differences between the reproduced results and those reported in the original paper.

## 3 State-of-the-Art

Research on hallucination detection increasingly considers both output-level and internal-state-based signals.

Chen et al. [1] proposed INSIDE, which uses hidden representations and the EigenScore metric to estimate semantic uncertainty. The method is directly relevant because it motivates the use of internal states for hallucination detection and evaluates the approach across multiple LLMs and QA benchmarks.

Sriraman et al. [2] introduced LLM-Check, which investigates hallucination detection from a single response using hidden states, attention maps, and output prediction probabilities. This work is a methodological baseline for comparing internal-state signals with output-level confidence.

Guo et al. [3] formalized confidence calibration and demonstrated the effectiveness of temperature scaling as a post-hoc calibration method. This provides the methodological foundation for the calibration part of the project.

Wang et al. [4] introduced self-consistency, which samples multiple reasoning paths and measures their agreement. It offers a useful output-level uncertainty baseline for comparison with hidden-state-based confidence.

Wei et al. [5] established chain-of-thought prompting as a major approach for eliciting intermediate reasoning in LLMs. This provides broader methodological background for studying representations during generation rather than evaluating only the final output.

The official INSIDE implementation is available at https://github.com/D2I-ai/eigenscore.

## 4 Goal of the Thesis

The main goal is to investigate whether internal representations of LLMs provide useful signals for detecting factual errors in generated answers, and to determine the earliest transformer layer at which such signals become reliable.

The thesis will pursue four specific objectives:

1. **Reproduction.** Implement and evaluate the EigenScore-based hallucination detection approach described in INSIDE.
2. **Earliest-layer analysis.** Investigate how the choice of transformer layer affects the ability to distinguish factual from incorrect answers, with the aim of finding the earliest layer that reliably predicts a factual error.
3. **Baseline comparison.** Compare internal-state-based scores with selected output-level uncertainty measures, such as token-level entropy, sequence log-probability, and self-consistency.
4. **Robustness analysis.** Examine how the number of generated responses and the amount of evaluation data affect detection performance.

Research questions:

- **RQ1.** How effectively can EigenScore detect factual errors in LLM-generated answers when the original approach is reproduced on a question-answering benchmark?
- **RQ2.** What is the earliest transformer layer whose internal representations provide a reliable signal for detecting factual errors?
- **RQ3.** Do internal-state-based uncertainty signals provide complementary information compared with output-level uncertainty measures?
- **RQ4.** How sensitive is detection performance to the number of sampled responses and the generation settings?

RQ1 establishes the reproduction baseline. RQ2 is the primary extension, while RQ3 and RQ4 provide supporting analyses.

## 5 Detailed Work Plan and Schedule

The research will be carried out in two semesters. The first semester focuses on literature review, environment setup, and baseline reproduction. The second semester focuses on the layer-wise extension, comparative experiments, robustness checks, and thesis writing.

### Semester 1

- **Literature review and protocol design.** Study the original INSIDE paper and code, review related work on hallucination detection and calibration, and define the experimental protocol.
- **Environment setup.** Set up dependencies, model checkpoints, dataset access, and a minimal generation pipeline.
- **Baseline reproduction.** Reproduce the EigenScore pipeline on a small subset of data, verify hidden-state extraction and score computation, then expand to a larger feasible sample.
- **Initial documentation.** Record model, dataset split, generation settings, and evaluation procedure to ensure reproducibility.

### Semester 2

- **Earliest-layer experiments.** Evaluate a selected set of layers, including early, middle, and late layers, and identify the earliest layer with reliable detection performance.
- **Baseline comparison.** Compare EigenScore with output-level uncertainty measures such as token entropy, sequence log-probability, and self-consistency.
- **Robustness checks.** Test sensitivity to the number of sampled responses, generation settings, and evaluation data size.
- **Analysis and writing.** Analyze results, write the thesis, and prepare the final presentation.
- **Dissemination.** Submit the thesis or a short paper to a relevant venue if time and results permit.

The schedule is provisional and should be adapted to the university's submission date and the time required to resolve environment or checkpoint issues.

## 6 Conclusion

This thesis investigates whether internal representations of LLMs can be used to detect factual errors and, in particular, how early such errors become detectable across transformer layers. By reproducing the INSIDE/EigenScore pipeline and extending it with a layer-wise analysis, the project aims to provide a reproducible baseline, an empirical earliest-layer analysis, and a comparative evaluation against output-level uncertainty measures. The results may also clarify the limitations of internal-state-based hallucination detection, including sensitivity to sampling parameters, computational cost, and generalization across models and benchmarks.

## References

1. Chen, C., Liu, K., Chen, Z., Gu, Y., Wu, Y., Tao, M., Fu, Z., & Ye, J. (2024). *INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection.* ICLR 2024.
2. Sriraman, G., et al. (2024). *LLM-Check: Investigating Detection of Hallucinations in Large Language Models.* NeurIPS 2024.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML 2017.
4. Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023.
5. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022.
