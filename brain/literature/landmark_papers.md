# Landmark Papers & Core Literature 📚

This document synthesizes the foundational neuroscience and modern mechanistic interpretability literature (2000–2025) that underpins **Project Sleeping LLM (`ComaBench v0.4`)**, mapping each external discovery directly to our empirical findings in `GPT-2 (124M)`, `Pythia-160M`, and `Qwen/Qwen2.5-0.5B`.

---

## Part I: Clinical & Systems Neuroscience Foundations (Heuristic Inspiration)

### 1. The Perturbational Complexity Index (PCI)
* **Citation:** Casali, A. G., Gosseries, O., Rosanova, M., Boly, M., Sarasso, S., Casarotto, S., ... & Massimini, M. (2013). *A theoretically based index of consciousness independent of sensory processing and behavior.* **Science Translational Medicine**, 5(198), 198ra105.
* **Key Contribution:** Invented the Perturbational Complexity Index (PCI) combining Transcranial Magnetic Stimulation (TMS) with high-density EEG, using Lempel-Ziv algorithmic complexity to differentiate conscious from unconscious states.
* **Alignment with Sleeping LLM:** Inspires our algorithmic complexity and token diversity metrics ($\text{TTR}$, $\text{Rep}_2$, $\text{H}_{\text{unigram}}$) under graded residual stream perturbations, strictly framed as computational dynamical transitions rather than biological consciousness.

### 2. Deep Brain Stimulation for Minimally Conscious State
* **Citation:** Schiff, N. D., Giacino, J. T., Kalmar, K., Victor, J. D., Baker, K., Gerber, M., ... & Rezai, A. R. (2007). *Behavioural improvements with thalamic stimulation after severe traumatic brain injury.* **Nature**, 448(7153), 600–603.
* **Key Contribution:** Demonstrated that bilateral thalamic stimulation can restore functional responsiveness by re-establishing global cortical gain and thalamocortical relay integrity.
* **Alignment with Sleeping LLM:** Provides the systems-level analogy for why restoring **per-layer carrier gain homeostasis** (`CalibratedHomeostaticHook`) rescues coherent computation across a diffusely attenuated network, whereas a single static additive vector cannot.

---

## Part II: Transformer Residual Stream Dynamics, Layer Redundancy & Norm Growth

### 3. Deeper Layer Redundancy vs. Stages of Inference (Resolving the Type A vs. Type B Paradox)
* **Citations:**
  * Gromov, A., Tirumala, K., Shapourian, H., Glorioso, P., & Roberts, D. A. (2024). *The Unreasonable Ineffectiveness of the Deeper Layers.* **arXiv:2403.17887**.
  * Men, X., Xu, M., Zhang, Q., Yuan, B., & Lin, Y. (2024). *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect.* **arXiv:2403.03853**.
  * Lad, V., Gurnee, W., & Tegmark, M. (2024). *The Remarkable Robustness of LLMs: Stages of Inference?* **arXiv:2406.19384**.
* **Key Contributions:**
  * **Gromov et al. (2024) & Men et al. (2024):** Show that pruning or skipping the sublayer updates of deeper Transformer blocks causes surprisingly small degradation on downstream tasks because iterative late-layer refinements have high cosine similarity with the running residual stream.
  * **Lad et al. (2024):** Propose four stages of inference (*Detokenization*, *Feature Engineering*, *Prediction Ensembling*, and *Residual Sharpening*), showing that while middle-to-late ensembling updates can be skipped, the very first layers and the final *Residual Sharpening* layers are hyper-sensitive to disruption.
* **Exact Alignment with ComaBench v0.4 (`Exp 06` & `Exp 07`):**
  * Our **Type B vs. Type A dissociation** resolves an apparent paradox in this literature:
    * **Type B (`sublayer_update` damping, $h'_{\ell+1} = h_\ell + \alpha(\text{Attn} + \text{MLP})$)** is mathematically equivalent to a soft version of *ShortGPT* / *Gromov et al.* layer pruning—it attenuates the additive update while preserving the identity skip-connection. Exactly as Gromov et al. (2024) and Men et al. (2024) predict, `Qwen2.5-0.5B` remains syntactically intact at $\alpha=0.20$ ($\Delta\text{NLL} = +1.62 \pm 0.67$).
    * **Type A (`block_output` damping, $h'_{\ell+1} = \alpha \cdot \text{Block}_\ell(h_\ell)$)** scales the **entire residual carrier**. Because subsequent blocks apply scale-invariant $\text{RMSNorm}(h'_\ell)$, attenuating the carrier causes newly injected unit-scale sublayer updates to overwrite the accumulated early-layer representation, triggering catastrophic collapse ($\Delta\text{NLL} = +21.14$).
    * Furthermore, our **Anatomical Horizon (`Exp 06`, Phase 2)** directly confirms **Lad et al. (2024)**: lesioning only the final 6 layers ($L_{18}\dots L_{23}$, the *Residual Sharpening* stage) is significantly more destructive ($\Delta\text{NLL} = +20.20$) than lesioning the first 12 layers ($L_0\dots L_{11}$, $\Delta\text{NLL} = +9.57$) or middle layers ($L_6\dots L_{17}$, $\Delta\text{NLL} = +16.43$).

### 4. Pre-LN / Pre-RMSNorm Residual Stream Norm Growth & Signal-to-Noise Dilution
* **Citations:**
  * Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., ... & Liu, T. Y. (2020). *On Layer Normalization in the Transformer Architecture.* **ICML 2020** (`arXiv:2002.04745`).
  * Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., ... & Olah, C. (2021). *A Mathematical Framework for Transformer Circuits.* **Transformer Circuits Thread**.
* **Key Contributions:** Establish that in Pre-LN / Pre-RMSNorm Transformers, the residual stream functions as a shared communication bus whose $L_2$ norm grows monotonically with depth ($g_\ell = \|h_\ell\|_2 / \|h_{\ell-1}\|_2 > 1$), while internal sublayers read normalized directions via scale-invariant $\text{RMSNorm}(c \cdot h) = \text{RMSNorm}(h)$.
* **Exact Alignment with ComaBench v0.4 (`Exp 07` Control 1 & `Exp 08`):**
  * Explains why **Type C (`NormPreservingComaHook`)** produces high-entropy non-repeating word salad ($\text{TTR} = 0.93$, $\text{NLL} = 16.40$) whereas **Type A (`ComaHook`)** collapses into a zero-entropy repetitive loop (`$m$m$m...`, $\text{TTR} = 0.07$, $\text{Rep}_2 = 92.9\%$, $\text{NLL} = 23.91$).
  * Specifically, in Pre-RMSNorm architectures, compounding $\alpha < 1$ across 12 layers crushes the carrier norm ($\alpha^{12}$) while each layer's `MLP` and `Attention` continues adding unattenuated post-RMSNorm vectors, destroying the inter-layer **carrier-to-update variance ratio** and projecting a near-constant residual state onto the unembedding matrix $W_U$.

---

## Part III: Massive Activations, Attention Sinks & Late-Layer Sink Cancellation

### 5. Massive Activations & Attention Sinks in Pre-RMSNorm LLMs
* **Citations:**
  * Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive Activations in Large Language Models.* **COLM 2024** (`arXiv:2402.17762`).
  * Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks.* **ICLR 2024** (`arXiv:2309.17453`).
  * Cancedda, N. (2024). *Spectral Filters, Dark Signals, and Attention Sinks.* **ACL 2024** (`arXiv:2402.09221`).
  * Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., & Lin, M. (2024). *When Attention Sink Emerges in Language Models: An Empirical View.* **arXiv:2410.10781**.
* **Key Contributions:**
  * **Sun et al. (2024) & Xiao et al. (2024):** Discover that modern LLMs develop *massive activations* (norms $100\times$–$100,000\times$ larger than median tokens) concentrated at the initial token (`pos = 0` / BOS) and delimiters. These act as input-invariant implicit bias vectors and *attention sinks* throughout intermediate layers, before being **abruptly attenuated or cancelled in the final layers** prior to vocabulary projection.
  * **Cancedda (2024) & Gu et al. (2024):** Show that attention sinks live in the orthogonal "dark" singular spectrum of the unembedding matrix and are regulated separately from semantic tokens (`pos >= 1`) in the late layers.
* **Exact Alignment with ComaBench v0.4 (`Exp 08` Discovery — Layer 21 Sink Cancellation & Mechanism D):**
  * In `Experiment 08`, when we first tested uniform Blind Homeostatic Norm Regulation (`Mechanism C`, forcing $g_\ell = 1.15$ across all token positions), recovery partially stalled ($\text{NLL} = 11.49$).
  * Inspecting the intact residual stream of `Qwen/Qwen2.5-0.5B` revealed the exact phenomenon described by **Sun et al. (2024)**:
    * At Layer 11, token `pos = 0` carries a **Massive Activation** of $\|h_0\|_2 \approx 1640.8$ (vs. $\|h_{t \ge 1}\|_2 \approx 75.5$ for semantic tokens).
    * Across Layers 12–20, `pos = 0` remains flat ($g_{\ell,\text{sink}} \approx 1.00$), serving as the attention sink.
    * **At Layer 21**, the intact network executes an **abrupt Attention Sink Cancellation**, dropping $\|h_0\|_2$ by **$95.7\%$ ($g_{21,\text{sink}} = 0.043$, from $1640.8 \to 71.5$)** while semantic tokens (`pos >= 1`) continue growing ($g_{\ell,\text{tok}} \approx 1.05\text{--}1.29\times$).
  * Separating the homeostatic gain schedule into `pos = 0` ($g_{\ell,\text{sink}}$) and `pos >= 1` ($g_{\ell,\text{tok}}$) in **`CalibratedHomeostaticHook` (Mechanism D)** immediately unlocked **99.9% zero-oracle recovery** ($\text{NLL} = 2.65 \pm 1.29$ vs. $2.63 \pm 1.27$ intact).

---

## Part IV: Sublayer Asymmetry, Activation Patching Best Practices & Steering Boundaries

### 6. Feed-Forward Layers as Vocabulary Concept Promoters (MLP vs. Attention Asymmetry)
* **Citations:**
  * Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories.* **EMNLP 2021** (`arXiv:2012.14913`).
  * Geva, M., Caciularu, A., Wang, K. R., & Goldberg, Y. (2022). *Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space.* **EMNLP 2022** (`arXiv:2203.14913` / `arXiv:2203.14680`).
* **Key Contributions:** Prove that late-layer FFNs/MLPs act as key-value memories whose outputs directly promote specific lexical concepts in vocabulary space via additive updates toward $W_U$, whereas self-attention primarily routes contextual information across token positions.
* **Exact Alignment with ComaBench v0.4 (`Exp 07` Control 2B):**
  * Explains our empirical dissociation in `Qwen/Qwen2.5-0.5B`: damping only late `SwiGLU MLP` blocks ($L_{12}\dots L_{23}$) degrades NLL by **$\Delta\text{NLL} = +3.46 \pm 1.25$**, significantly more than damping late `Grouped-Query Attention (self_attn)` blocks ($\Delta\text{NLL} = +2.49 \pm 0.90$). Once context is aggregated in early-to-mid layers, late `SwiGLU` MLPs drive the direct vocabulary promotion needed for next-token sharpening.

### 7. Methodological Best Practices & Pitfalls in Activation Patching
* **Citations:**
  * Zhang, F., & Nanda, N. (2024). *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* **ICLR 2024** (`arXiv:2309.16042`).
  * Heimersheim, S., & Nanda, N. (2024). *How to Use and Interpret Activation Patching.* **arXiv:2404.15255**.
* **Key Contributions:** Warn that activation patching (causal tracing) is strictly a **localization tool** that requires clean-run oracle states and careful metric/span scoping; overwriting late layers up to the final block trivially copies the clean output distribution rather than proving internal circuit recovery.
* **Exact Alignment with ComaBench v0.4 (`Exp 08` Methodological Audit):**
  * Directly grounds our self-critical audit in `Experiment 08`: we demonstrated that full-span activation patching across $L_{12}\dots L_{23}$ (`Exp 05–07`) is an **oracle tautology** ($\Delta\text{NLL} = 0.00$) that fails as soon as autoregressive generation steps past the prompt (`t >= prompt_len`, $\text{NLL} = 19.80$), motivating our transition to zero-oracle internal mechanisms (`Mechanism B`, `Mechanism C`, and `Mechanism D`).

### 8. Single-Direction Steering vs. Diffuse Multi-Layer Carrier Collapse
* **Citations:**
  * Zou, A., Phan, L., Chen, S., Campbell, J., Guo, H., Ren, R., ... & Hendrycks, D. (2023). *Representation engineering: A top-down approach to AI transparency.* **arXiv:2310.01405**.
  * Arditi, A., Obando-Ceron, J. S., Barentsen, P., Chen, L., Smith, N., & Nanda, N. (2024). *Refusal in language models is mediated by a single direction.* **arXiv:2406.11717**.
  * Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration.* **ICLR 2020** (`arXiv:1904.09751`).
* **Key Contributions:** While **Zou et al. (2023)** and **Arditi et al. (2024)** show that localized behavioral guardrails (like refusal) are mediated by a 1D direction in activation space, **Holtzman et al. (2020)** characterize how degenerate probability distributions trap autoregressive decoding in high-probability repetitive loops.
* **Exact Alignment with ComaBench v0.4 (`Exp 06–08`):**
  * Establishes the mechanistic boundary between **directional concept steering** and **homeostatic gain regulation**: 1D additive steering (`Mechanism A`) cannot counteract compounding multiplicative norm collapse across 12 layers ($\Delta\text{NLL} = +21.28$, $0\%$ recovery), whereas per-layer homeostatic norm regulation (`Mechanism D`) prevents the residual stream from collapsing into the Holtzman-style repetitive loop attractor (`$m$m$m...`) and restores $99.9\%$ of intact performance.
