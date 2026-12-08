# Data Licenses & Attribution Notice

The code in `kannada_science/` builds on [llama2.c](https://github.com/karpathy/llama2.c) (MIT License).

The Kannada science corpus collected by the scripts in this directory uses only openly licensed educational materials, with per-item metadata and license tags preserved in the generated JSONL files:

1. **Karnataka State Board Kannada Science e-Content (DIKSHA)**
   - **Source:** [DIKSHA](https://diksha.gov.in) (`board: State (Karnataka)`, `medium: Kannada`, `subject: Science`)
   - **Authors / Creators:** DSERT Karnataka / Karnataka state educators
   - **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
   - **Note:** Copyrighted KTBS print PDFs marked `"© KTBS — NOT TO BE REPUBLISHED"` are explicitly excluded from the corpus.

2. **Kannada Wikipedia Science Articles**
   - **Source:** [Kannada Wikipedia](https://kn.wikipedia.org)
   - **Authors:** Wikipedia contributors
   - **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**)

3. **Self-Written Evaluation & Training Q&A Pairs**
   - `corpus/qa_eval50.jsonl` and `corpus/qa_authored_train.jsonl` are original Kannada science Q&A pairs written for grounded evaluation and training (released under MIT / CC BY 4.0).
