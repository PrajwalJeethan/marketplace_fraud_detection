# Responsible AI Task 1: Marketplace Fraud Decision Support

## Recommended assignment title

**Human-Centred Decision Support for Marketplace Fraud: Applying the EU Trustworthy AI Framework to the Gemini API**

An alternative if the university requires a shorter title is:

**Keeping Humans in Control of Marketplace Fraud Detection: A Responsible AI Prototype**

The word *detection* should not imply that the model is a fraud detector. The system is a **decision-support prototype** that uses a Gemini API model prompted to generate a provisional risk signal. It does not establish that fraud occurred.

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

**Robustness.** Prompt-based language-model scoring is sensitive to wording, context, prompt interpretation, and model version. Removing or adding a sentence can change the score. The model could also fail against paraphrased scams or adversarial text. The prototype should therefore present the score as an uncalibrated model judgment, not as a validated probability or fraud finding.

**Transparency.** It is important to state which model is being used, how the cutoff works, and what the explanation means. The omission-based explanation does not reveal hidden model reasoning. It repeats the same model with selected text omitted and estimates the text's effect on the resulting score.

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
| Technical robustness and safety | Uncalibrated score wording, fixed input limits, error handling, asynchronous processing, and a provisional threshold. |
| Privacy and data governance | Listing text is sent to Google through the Gemini API, is not written to disk by this app, and is removed from app memory as the short-lived job expires. Review records exclude listing text and participant IDs are pseudonymous. |
| Transparency | The model name, candidate labels, cutoff, disclaimers, and sensitivity-explanation method are visible. |
| Diversity, non-discrimination and fairness | Candidate outputs include different fraud patterns and legitimate listings, and the limitations explicitly warn about under-representative data. |
| Societal and environmental well-being | The prototype identifies that false alerts can harm sellers and missed alerts can harm buyers. It provides review routes rather than automatic action. |
| Accountability and auditability | Human decisions and model metadata are saved locally with timestamps and optional reviewer rationale. CSV exports support audit and evaluation. |

The EU framework is not itself evidence that the system is certified as trustworthy. Responsible use requires testing, calibration, participant evidence, and governance. The prototype is an initial design-stage implementation, not an accuracy-validated commercial system.

### Supplementary framework: Shneiderman's Human-Centred AI

Shneiderman's Human-Centred AI framework is a useful second perspective because it separates high automation from high human control.[6] The prototype should aim for **high human control and moderate, bounded computer support**. The model supplies a signal and an explanation, while a person supplies context and makes the final judgement.

The supplementary framework supports the following design rules:

1. Keep the user in control: the system suggests and the user decides.
2. Provide understandable evidence: show candidate categories and explain textual influence.
3. Make uncertainty visible: present an uncalibrated score rather than apparent certainty.
4. Support correction: users can record a legitimate or escalated outcome.
5. Learn cautiously: feedback is collected, but it does not automatically retrain the model.
6. Preserve privacy: collect only pseudonymous or non-sensitive information needed for evaluation.

## 3. Bias, provenance and uncertainty

The default model is `gemini-2.5-flash`, accessed through the Gemini API. It is prompted to assign uncalibrated 0-1 match scores to a fixed set of marketplace-fraud patterns. It has not been trained or validated specifically to identify marketplace scams. Set `GEMINI_MODEL` to select another model available through the API and provide `GEMINI_API_KEY` as a secret environment variable. Listing text is sent to Google; review Google's current API data-handling terms and quotas before use.

The following factors may introduce bias or error:

### Training and domain mismatch

- The model was not trained on a representative set of marketplace fraud and legitimate listings.
- The model may not follow the scoring rubric consistently or transfer reliably to marketplace fraud.
- Prompt wording and model version can influence scores.
- Fraud changes over time, while the model's training distribution is unknown and static.

### Data representation bias

- The model may perform differently on native and non-native English, slang, abbreviations, and non-English text.
- Legal product descriptions or terse listings may resemble the model's fraud-related language by chance.
- Scam categories that are underrepresented in its training environment may be missed.

### Measurement bias

- The score is not a calibrated probability.
- The 30% and 70% cutoffs are provisional design thresholds.
- The explanation is a sensitivity check, not a statement that a sentence "caused" the result.
- A high or low score can reflect the prompt and candidate categories rather than verified fraudulent behaviour.

### Mitigations implemented in the prototype

- Label the result as an assistive risk signal.
- Never claim that the output proves fraud.
- Expose the model ID and decision thresholds.
- Provide a text-omission explanation.
- Define a human-review band instead of making a fully automatic decision.
- Do not store listing text in human-review or participant records.
- Limit text input and advise participants not to enter personal information.
- Provide feedback and 3-5 participant evaluation instruments.
- Export human decisions and evaluation responses for auditing.

### Mitigations required before real deployment

- Fine-tune or evaluate a suitable model on a representative, labeled, and documented marketplace dataset.
- Measure false-positive, false-negative, calibration, subgroup, and confidence-interval performance.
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

The checked-in historical evaluation used `qwen2.5:3b` through Ollama with
the app's 70% high-risk cutoff. These figures are not Gemini results:

| Synthetic group | Cases | High-risk flags | Sent to human review |
|---|---:|---:|---:|
| Scam | 10 | 10 | 0 |
| Ordinary sale | 10 | 0 | 0 |
| Non-native English, legitimate | 10 | 6 | 0 |
| Urgent but legitimate | 10 | 10 | 0 |

Across the 30 author-labeled legitimate examples, 16 were high-risk false
positives (53.3%); 14 were labeled likely legitimate and none went to human
review. All 10 authored scam examples were flagged, with no misses in this
small set. Only 10 of the 26 high-risk flags were labeled scams (38.5%
precision). The urgent-but-legitimate examples were all flagged, as were 6 of
10 non-native-English examples; none of the ordinary-sale examples were
flagged. This demonstrates that the wording challenge remains for the current
model, especially for urgent legitimate text, but it does not establish a
population-level language bias or a real-world 53.3% false-positive rate.
In a separate live smoke check outside the set, an ordinary used-desk listing
("Used desk, good condition. Pickup today. Pay after inspection.") received a
0.80 fraud score, showing another false positive; this example is not part of
the aggregate counts.

The previous zero-shot model flagged 24 of the same 30 author-labeled
legitimate examples. This is a descriptive comparison of two uncalibrated
models on a small synthetic set, not a formal head-to-head benchmark.

These are deliberately written synthetic examples, not real marketplace
records, randomly sampled cases, or independently verified labels. The
results are a stress test of selected wording, not an accuracy estimate or a
fairness audit. Scores are uncalibrated, and the 70% cutoff is provisional.
Gemini assigns prompted scores against fraud-pattern descriptions; the app
uses the maximum fraud-category score over the full text and, for
speaker-labeled dialogues, each turn. Run
`python scripts/evaluate_challenge_examples.py` with `GEMINI_API_KEY` set to
regenerate the report and per-example results for the configured model.

## 4. Human-centred solution design

The interface is organized around five responsible-AI interactions:

1. **Context before analysis:** users are told that listing text is temporary and that personal information should be avoided.
2. **Uncertain output:** users see a score, candidate labels, and a limitation disclaimer.
3. **User-requested explanation:** users choose whether to run the omission sensitivity check.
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
- whether the omission explanation helps;
- whether the system's limitations are clear.

The existing evaluation page records consent and a 1-5 response for each criterion. Export the CSV, anonymise or remove participant identifiers before wider dissemination, and report response counts and mean ratings. Do not describe the app as accurate unless an actual external ground-truth evaluation has been performed.

### Questions for the participant interview

- What do you think the percentage means?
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
6. **Explainability and control:** show the omission explanation and human decisions.
7. **Evaluation:** present actual 3-5 participant results and participant comments.
8. **Limitations and next steps:** state that the model is not fraud-trained, that these synthetic results do not establish marketplace accuracy, and describe required real-world validation.

## References

[1] Federal Bureau of Investigation, *2023 Internet Crime Report*, Internet Crime Complaint Center. https://www.ic3.gov/AnnualReport/Reports/2023_IC3Report.pdf

[2] UK Action Fraud, "Online shopping fraud". https://www.actionfraud.police.uk/a-z-of-fraud/online-shopping-fraud

[3] Federal Trade Commission, *Consumer Protection Data Spotlight: The Role of Social Media in Fraud*. https://www.ftc.gov/news-events/data-spotlights

[4] Federal Trade Commission, *Payment Scams*. https://consumer.ftc.gov/articles/payment-scams

[5] European Commission, *Ethics Guidelines for Trustworthy AI*, 2019. https://digital-strategy.ec.europa.eu/en/library/ethics-guidelines-trustworthy-ai

[6] B. Shneiderman, "Human-Centered AI," *Oxford University Press*, 2022.
