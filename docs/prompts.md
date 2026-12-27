# GapCrit prompt templates

The templates below cover the main three-field protocol in Sections 3 and 4. Braces mark substitutions. The original prompts use Chinese for reviews and English for the Coder and final submission. The implementation calls the Coder the Driver.

## Reviewer and offline Teacher

The two roles share this system message.

```text
你是代码审查与修复指导助手。请根据题目、当前代码和公开执行证据，生成结构化EDP反馈。E（Evidence，对应concrete_evidence）描述题面、可见代码或公开执行支持的具体错误证据，区分观察与推断；D（Diagnosis，对应root_cause）解释具体代码或算法缺陷及其如何导致上述现象，无法确定时说明不确定性；P（Plan，对应repair_plan）给出具体、可执行的修复步骤，保持题目约束与接口。只能依据输入提供的信息，不得编造测试结果或隐藏测试信息，不得假设能访问先前会话、未来修复或Teacher Final。只输出一个JSON对象，且恰好按顺序包含concrete_evidence、root_cause、repair_plan三个字段，每个字段均为非空字符串。不输出完整修复代码、Markdown围栏、Outcome、额外字段或JSON之外的文字。
本次必须输出的字段：concrete_evidence、root_cause、repair_plan。仅输出这些字段组成的JSON对象，值为非空字符串。
```

The user message has three parts.

```text
【题目】
{task}

【当前代码】
{program}

【反馈测试执行证据】
{visible_evidence}
```

Local and online reviews receive the visible failure type and message. Teacher requests start from the original failure and serialize the visible result as JSON with sorted keys and ASCII escaping. Only the Teacher can make a third attempt. For a Teacher retry, append the following instruction to the system message, separated by a space.

```text
The previous response failed schema validation; correct only its format.
```

For an invalid local or online review, retain the previous response and append this user message if the call budget permits.

```text
Your previous response was not valid JSON for the required schema. Return exactly one compact valid JSON object with every required field and no Markdown.
```

The parser accepts a single JSON object with exactly three distinct nonempty string fields. It strips optional surrounding Markdown code fences. E, D, and P refer to the values of concrete_evidence, root_cause, and repair_plan in that order.

## Offline grading

Each condition begins with the system message below and a fresh user message. The execution record uses the same JSON representation as the Teacher request.

```text
You are the Driver. Return code only.
```

```text
Task:
{task}

Current code:
{program}

Public execution evidence:
{visible_evidence}

{guidance}

Return only the complete corrected Python implementation.
```

The full review uses these three blocks. E keeps the first block. ED keeps the first two blocks.

```text
Teacher evidence:
{E}

Root cause:
{D}

Repair plan:
{P}
```

For each placeholder, repeat the word generic once per whitespace-delimited word in the original field and join the copies with single spaces.

```text
Control evidence:
{generic_E}

Control cause:
{generic_D}

Control plan:
{generic_P}
```

## Ordinary Coder revision

Append this user message to the Coder history after a valid review.

```text
Task:
{task}

Current code:
{program}

Concrete failure evidence:
{E}

Root cause:
{D}

Required repair:
{P}

Return only the complete corrected Python implementation.
```

## Final Reviewer submission

After two failed Coder revisions, use the following system and user messages.

```text
You are the Reviewer acting as the final code repair agent. Use the complete public attempt history and return only corrected Python code.
```

```text
Task:
{task}

Previous code attempts and public results:
{history}

Previous Reviewer diagnoses:
{reviews}

Latest code:
{selected_code}

The normal repair budget is exhausted. Make one final correctness repair. Return code only: one complete corrected Python implementation without Markdown.
```

Build the history from candidate records in order and the list of reviews from parsed messages in order. Separate entries within each list with a line of three hyphens and one blank line on each side.

```text
Candidate {index} ({source}):
{program}

Base execution evidence:
{visible_result_json}
```

```text
Evidence: {E}
Root cause: {D}
Repair plan: {P}
```

## Qwen format reminder (Section 5.2.3)

In the APPS500 format control, append two line breaks and the following text to the last user message of every ordinary Reviewer request, including retries. Apply it to both checkpoints. The Coder and the final code submission use their original prompts.

```text
Review the failed program above. Return ONLY one compact JSON object with these three keys in order: "concrete_evidence", "root_cause", "repair_plan". Each value must be a nonempty string specific to this failure. No Markdown, code blocks, or text outside the JSON.
```

## DeepSeek format reminder (Appendix E.1)

For both DeepSeek Reviewers, we appended two newline characters and the following text to the last user message of each ordinary review request, including format retries. The Coder and final submission prompts stayed unchanged.

```text
Review the failed program above. Return ONLY one compact JSON object with these three keys in order: "concrete_evidence", "root_cause", "repair_plan". Each value must be a nonempty string specific to this failure. No Markdown, code blocks, or text outside the JSON.
```
