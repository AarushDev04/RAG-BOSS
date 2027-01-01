# HotpotQA demo corpus

The corpus is a bounded sample of the HotpotQA distractor training split, accessed through the [Hugging Face dataset service](https://huggingface.co/datasets/hotpotqa/hotpot_qa). HotpotQA and the processed Wikipedia corpus are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [original project](https://github.com/hotpotqa/hotpot) and [corpus notice](https://hotpotqa.github.io/).

The importer selects the first unique paragraph for each title, normalizes whitespace, and groups sentences into chunks of at most 1,800 characters. Each chunk includes a link to its Wikipedia article. The adapted corpus is distributed under CC BY-SA 4.0. Questions, answers and supporting-fact labels are not included.

HotpotQA is by Zhilin Yang and colleagues, *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018.

From `backend`, run `python -m app.rag.import_hotpot` to reproduce the sample. The selected rows depend on the upstream dataset revision. Run `python -m app.rag.precompute` to regenerate embeddings through the gateway. This incurs live model usage and requires project approval for more than 20 inputs. The manifest records the model, dimensions and corpus hash.
