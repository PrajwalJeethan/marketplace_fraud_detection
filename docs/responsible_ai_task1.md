# Responsible AI Task 1: Marketplace Fraud Decision Support

## Recommended assignment title

**Human-Centred Decision Support for Marketplace Fraud: Applying the EU Trustworthy AI Framework to a Local Ollama Language Model**

An alternative if the university requires a shorter title is:

**Keeping Humans in Control of Marketplace Fraud Detection: A Responsible AI Prototype**

The word *detection* should not imply that the model is a fraud detector. The system is a **decision-support prototype** that uses an Ollama-served language model prompted to generate a provisional risk signal. It does not establish that fraud occurred.

## 1. Human-Centred AI problem

### 1.1 Problem context

Online marketplaces allow buyers and sellers to interact with limited formal authentication. Fraud can include advance-payment requests, off-platform payment, fake delivery companies, phishing links, payment-verification requests, counterfeit goods, and non-delivery. A successful transaction therefore requires a person to interpret both the evidence and the uncertainty.

This problem matters because an incorrect warning can harm a legitimate seller or disrupt a legitimate transaction, while a missed warning can expose a victim to financial loss, coercion, identity theft, or stress. A text classifier can help a reviewer perform an initial triage, but it must not make the final decision.

### 1.2 Real-world evidence

The scale and nature of this problem are documented in several sources:

- The FBI Internet Crime Complaint Center's 2023 Internet Crime Report identifies non-payment and non-delivery as major categories of reported internet crime. The report also demonstrates that reported losses are substantial and that digital fraud is an ongoing cross-platform problem.[1]
- The UK's Action Fraud service describes online-shopping fraud, including criminals taking payment for goods that are never delivered or sending a buyer a fraudulent payment or delivery link.[2]
- The US Federal Trade Commission reports that social-media and online-shopping fraud routinely uses urgency, fake payment links, advance fees, and requests to move a conversation or payment outside the marketplace.[3]
- Buyer-seller scams can involve a person posing as a courier or claiming that a buyer must "verify" a payment. The common real-world pattern is not only unusual language: the scammer creates urgency, removes the platform's oversight, and asks for information or money before goods are delivered.[4]

These examples show why a human-centred system should not simply label a listing as good or bad. It should surface warning signs, explain which text influenced the result, preserve reviewer judgement, and direct uncertain cases to further evidence.

### 1.3 Ethical challenges

The prototype is primarily concerned with fairness, robustness, transparency, privacy, and human agency.

**Fairness and bias.** The model may associate ordinary language, regional dialect, technical language, or low-quality descriptions with fraud. Legitimate listings may use urgent wording, unconventional spelling, abbreviations, or non-native English. Conversely, a sophisticated scam may use calm, conventional language. The model is not trained on a representative marketplace dataset, so a correct-looking label would be misleading.

**Robustness.** Prompt-based language-model assessments are sensitive to wording, context, prompt interpretation, and model version. Removing or adding a sentence can change the result. The model could also fail against paraphrased scams or adversarial text. The prototype presents qualitative labels as unvalidated model judgments, not verified fraud findings.

**Transparency.** It is important to state which model is being used, what its qualitative labels mean, and what the explanation means. The optional LLM-generated post-hoc explanation is not hidden model reasoning and may be inaccurate, even when its quoted evidence appears in the input.

**Privacy.** Listing descriptions may contain names, addresses, account names, telephone numbers, payment identifiers, or links. The prototype limits text length, warns against personal information, holds listing text in memory while a job runs, and does not place listing text in the review or participant databases. Nevertheless, local processing is a partial measure rather than a complete privacy programme.

**Human agency.** The system must remain an assistant. It never removes a listing or contacts a user. The reviewer can confirm suspicion, mark the listing legitimate, or escalate it for more evidence.

## 2. Responsible AI framework

### Recommended primary framework: EU Ethics Guidelines for Trustworthy AI

Use the European Commission's **Ethics Guidelines for Trustworthy AI** as the primary framework. It is suitable because it evaluates the complete relationship between system behaviour and human use. It addresses human agency and oversight, technical robustness and safety, privacy and data governance, transparency, diversity and fairness, societal and environmental well-being, and accountability.[5]

This choice is especially appropriate for a prototype that:

- provides an advisory result rather than an automated enforcement decision;
- needs an understandable explanation and visible limitations;
- gives users choices rather than hiding the final decision;
- processes potentially personal information;
- may affect buyers or sellers with unequal consequences; and
- is not yet validated on marketplace-specific data.

The EU framework should be described through the implementation, not merely listed as a set of principles. Table 1 provides the relevant mapping.

| EU requirement | Application in this prototype |
|---|---|
| Human agency and oversight | Reviewers can confirm, reject, or escalate the model output. The system never acts on a listing. |
| Technical robustness and safety | Qualitative assessment wording, fixed input limits, error handling, and asynchronous processing. |
| Privacy and data governance | Listing text is not written to disk and is removed as the short-lived job expires. Review records exclude listing text and participant IDs are pseudonymous. |
| Transparency | The model name, qualitative assessment, risk patterns, disclaimers, and post-hoc explanation method are visible. |
| Diversity, non-discrimination and fairness | Candidate outputs include different fraud patterns and legitimate listings, and the limitations explicitly warn about under-representative data. |
| Societal and environmental well-being | The prototype identifies that false alerts can harm sellers and missed alerts can harm buyers. It provides review routes rather than automatic action. |
| Accountability and auditability | Human decisions and model metadata are saved locally with timestamps and optional reviewer rationale. CSV exports support audit and evaluation. |

The EU framework is not itself evidence that the system is certified as trustworthy. Responsible use requires testing, calibration, participant evidence, and governance. The prototype is an initial design-stage implementation, not an accuracy-validated commercial system.

### Supplementary framework: Shneiderman's Human-Centred AI

Shneiderman's Human-Centred AI framework is a useful second perspective because it separates high automation from high human control.[6] The prototype should aim for **high human control and moderate, bounded computer support**. The model supplies a signal and an explanation, while a person supplies context and makes the final judgement.

The supplementary framework supports the following design rules:

1. Keep the user in control: the system suggests and the user decides.
2. Provide understandable evidence: show candidate categories and explain textual influence.
3. Make uncertainty visible: provide an explicit uncertain assessment and recommend human review where context is needed.
4. Support correction: users can record a legitimate or escalated outcome.
5. Learn cautiously: feedback is collected, but it does not automatically retrain the model.
6. Preserve privacy: collect only pseudonymous or non-sensitive information needed for evaluation.

## 3. Bias, provenance and uncertainty

The default model is `qwen2.5:3b`, served through the configured Ollama endpoint. It is prompted to return one of three qualitative assessments and supported marketplace-fraud patterns. It has not been trained or validated specifically to identify marketplace scams. Set `OLLAMA_MODEL` to use another model available to the configured Ollama service.

The following factors may introduce bias or error:

### Training and domain mismatch

- The model was not trained on a representative set of marketplace fraud and legitimate listings.
- The model may not follow the scoring rubric consistently or transfer reliably to marketplace fraud.
- Prompt wording and model version can influence assessments.
- Fraud changes over time, while the model's training distribution is unknown and static.

### Data representation bias

- The model may perform differently on native and non-native English, slang, abbreviations, and non-English text.
- Legal product descriptions or terse listings may resemble the model's fraud-related language by chance.
- Scam categories that are underrepresented in its training environment may be missed.

### Measurement bias

- The assessment is not validated evidence of fraud or safety.
- The LLM-generated post-hoc explanation is not hidden reasoning and may be inaccurate, even when its quoted text appears in the input.
- An assessment can reflect prompt interpretation and the selected pattern categories rather than verified fraudulent behaviour.

### Mitigations implemented in the prototype

- Label the result as an assistive risk signal.
- Never claim that the output proves fraud.
- Expose the model ID, qualitative assessment, and identified patterns.
- Provide an optional LLM-generated post-hoc explanation with input-grounded quotes.
- Recommend human review for uncertain cases instead of making an automatic decision.
- Do not store listing text in human-review or participant records.
- Limit text input and advise participants not to enter personal information.
- Provide feedback and 3-5 participant evaluation instruments.
- Export human decisions and evaluation responses for auditing.

### Mitigations required before real deployment

- Fine-tune or evaluate a suitable model on a representative, labeled, and documented marketplace dataset.
- Measure false-positive, false-negative, subgroup, and confidence-interval performance.
- Define appeal, escalation, and record-retention procedures.
- Obtain independent ethical and security review.
- Perform accessibility and low-literacy user testing.
- Add authentication and role-based permissions before human decisions are used in a real organisation.
- Conduct regular fairness, drift, and adversarial-text monitoring.

### Synthetic challenge-set evidence

To turn the presentation's "source of challenges" into a concrete model check,
the repository now includes 40 short, synthetic listings and buyer-seller
conversations: 10 scams, 10 ordinary sales, 10 legitimate examples written in
non-native English, and 10 urgent but legitimate examples. The labeled inputs
are in [`data/challenge_examples.csv`](../data/challenge_examples.csv), and
the predictions and runnable evaluator are linked from the
[challenge-set report](./challenge_examples_report.md).

The checked-in evaluation and per-example CSV were generated by the previous
numeric-score implementation and are not evidence about the current qualitative
system. The evaluator now records each qualitative assessment, treats
`potential_warning_signs` as a positive prediction, and reports `uncertain`
cases separately as requiring human review. No fresh qualitative run has been
recorded yet. Run `python scripts/evaluate_challenge_examples.py` with the
configured Ollama service to produce current results.

These are deliberately written synthetic examples, not real marketplace
records, randomly sampled cases, or independently verified labels. Any results
are a small wording stress test, not an accuracy estimate or a fairness audit.

## 4. Human-centred solution design

The interface is organized around five responsible-AI interactions:

1. **Context before analysis:** users are told that listing text is temporary and that personal information should be avoided.
2. **Uncertain output:** users see a qualitative assessment, supported risk patterns, and a limitation disclaimer.
3. **User-requested explanation:** users choose whether to request an LLM-generated post-hoc explanation.
4. **Human control:** users can confirm the warning, mark it legitimate, or escalate it.
5. **Feedback and study evidence:** users can state whether the result was helpful and participants can rate understanding, control, trust, and feedback ease.

Feedback does not automatically retrain or update the model. This is a privacy-preserving and safety-oriented choice for the prototype. It prevents one user's disagreement from silently changing later decisions.

## 5. Proposed evaluation plan

Recruit 3-5 users or user representatives, subject to informed consent and any university research or ethics approval. Include:

- at least one ordinary or legitimate listing;
- at least one obvious suspicious listing;
- at least one borderline or ambiguous listing;
- at least one listing with urgent but ordinary wording;
- if possible, representatives with different reading or language backgrounds.

Ask participants to complete each scenario and rate:

- whether they understand what the AI is doing;
- whether they feel in control;
- whether they know when to trust or question the result;
- whether feedback is easy to give;
- whether the post-hoc explanation helps;
- whether the system's limitations are clear.

The existing evaluation page records consent and a 1-5 response for each criterion. Export the CSV, anonymise or remove participant identifiers before wider dissemination, and report response counts and mean ratings. Do not describe the app as accurate unless an actual external ground-truth evaluation has been performed.

### Questions for the participant interview

- What do you think each assessment means?
- What evidence did you use to make the final decision?
- Did you feel able to disagree with the model?
- Did the explanation make the listing easier or harder to understand?
- Did the interface encourage appropriate caution or excessive trust?
- What information or control is missing?

## 6. Responsible-AI claims

The prototype can responsibly claim that it:

- keeps a human decision-maker in control;
- makes uncertainty and model limitations visible;
- supports explanation and correction;
- collects participant feedback with consent;
- does not store listing text in review records;
- does not make automatic listing changes.

It must not yet claim that it:

- accurately detects fraud;
- provides calibrated probabilities;
- is free from bias;
- is compliant with a complete legal or organisational privacy programme;
- is ready for live marketplace moderation.

## 7. Presentation outline

A five-minute presentation can use this structure:

1. **Introduction:** full name, student ID, subject of study.
2. **Problem:** explain marketplace fraud and show one advance-payment and one payment-verification example.
3. **Source of challenges:** show the 40-example synthetic test and its measured 24/30 legitimate high-risk false positives, 6/30 human-review escalations, 10/10 scam flags, and explicit limits.
4. **Framework:** introduce the EU Trustworthy AI framework and Shneiderman's human-centred layer.
5. **Demonstration:** analyse an ordinary and suspicious listing.
6. **Explainability and control:** show the post-hoc explanation and human decisions.
7. **Evaluation:** present actual 3-5 participant results and participant comments.
8. **Limitations and next steps:** state that the model is not fraud-trained, that these synthetic results do not establish marketplace accuracy, and describe required real-world validation.

## References

[1] Federal Bureau of Investigation, *2023 Internet Crime Report*, Internet Crime Complaint Center. https://www.ic3.gov/AnnualReport/Reports/2023_IC3Report.pdf

[2] UK Action Fraud, "Online shopping fraud". https://www.actionfraud.police.uk/a-z-of-fraud/online-shopping-fraud

[3] Federal Trade Commission, *Consumer Protection Data Spotlight: The Role of Social Media in Fraud*. https://www.ftc.gov/news-events/data-spotlights

[4] Federal Trade Commission, *Payment Scams*. https://consumer.ftc.gov/articles/payment-scams

[5] European Commission, *Ethics Guidelines for Trustworthy AI*, 2019. https://digital-strategy.ec.europa.eu/en/library/ethics-guidelines-trustworthy-ai

[6] B. Shneiderman, "Human-Centered AI," *Oxford University Press*, 2022.
