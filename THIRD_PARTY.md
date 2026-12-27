# Third-party notices

The license for the project's original code is pending. External components and data retain their respective terms.

## Code

[third_party/CTRL/](third_party/CTRL/) contains the local single-device APPS runtime and MBPP+ oracle helpers used with the project's evaluator. The CTRL adaptation is based on [HKUNLP/critic-rl at revision 13dc710](https://github.com/HKUNLP/critic-rl/tree/13dc7109ee60ebc7ac13ebf49706db1cfe550e22). The upstream [Apache License 2.0](third_party/CTRL/LICENSE) is retained. The two helpers contain local changes for shared base weights, adapter training and evaluation of large reference outputs. The oracle helper includes reference snippets for MBPPPlus/255 and MBPPPlus/630.

## Benchmarks and optional text archives

- [APPS](https://github.com/hendrycks/apps) supplies adaptation problems and the held-out APPS500 panel.
- [HumanEval](https://github.com/openai/human-eval), [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) and [EvalPlus](https://github.com/evalplus/evalplus) supply the programming tasks, reference material and enhanced tests.
- The optional inputs archive includes the [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) tokenizer with its accompanying `tokenizer/LICENSE`. The transfer experiments use [DeepSeek-Coder-6.7B-Instruct](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct). Model weights are obtained separately.
- The text archives also contain model-generated programs, feedback and execution records, including MiniMax-M2.7 responses. Check the applicable benchmark, model and service terms before sharing these files.

The [data guide](docs/data.md) describes the compact records and the contents of each archive. Python dependencies are installed separately under their upstream licenses.
