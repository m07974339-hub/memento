# Reverse Tree SDR Pipeline — End-to-End Architecture

## Overview

An iterative learning agent for B2B sales value proposition generation. Given a seller, customer, and product(s), the system researches the web and synthesizes a comprehensive value proposition with evidence. It learns across samples via 5 memory artifacts that improve over time.

---

## 1. Input Format

Each sample contains:

| Field | Description |
|-------|-------------|
| `seller_company` | Vendor/provider (e.g., "Accenture") |
| `customer_company` | Target buyer (e.g., "AXA") |
| `products` | List of products being pitched (e.g., ["Guidewire ClaimCenter", "AWS"]) |
| `industry` | Customer industry (optional) |
| `published_date` | Date cutoff for web search (prevents data leakage) |
| `ground_truth_pitch` | Dict with `pitch_points` — scoring ground truth from real customer success stories |

**Root question generated:**
> "What Value Proposition should a BDR from {seller} use to pitch {products} to {customer}?"

---

## 2. Tree Decomposition

The root question is broken into a hierarchical tree of sub-questions via `question_breakdown()`.

### Process (Breadth-first, max depth = 2):

```
Root Question
├── Sub-Q 1 (e.g., "What are the core capabilities of {product}?")
│   ├── Sub-Sub-Q 1.1
│   └── Sub-Sub-Q 1.2
├── Sub-Q 2 (e.g., "What pain points does {customer} face?")
│   ├── Sub-Sub-Q 2.1
│   └── Sub-Sub-Q 2.2
└── Sub-Q 3 (e.g., "What regulatory requirements apply?")
    └── ...
```

### Injected at depth 0 (root decomposition only):
- **Craft Knowledge** (filtered) — methodology learnings guide what dimensions to explore
### Key constraints:
- Each sub-question must be self-contained (no pronouns, explicit entity names)
- Budget caps per depth level limit tree width
- Deduplication prevents redundant questions

---

## 3. Solving Each Node: ReAct Agent Loop

Each leaf node is solved by an autonomous ReAct agent (`get_answer()`) with max N steps.

### Agent Tools:

| Tool | Purpose |
|------|---------|
| **SEARCH_MEMORY** | Recall from craft knowledge + scratchpad (short-term findings) |
| **SEARCH_WEB** | Google search with date cutoff, returns top-10 ranked results |
| **SCRAPE_RESULTS** | Scrape 1-3 URLs, extract evidence + side findings |
| **GENERATE_ANSWER** | Final synthesis from all gathered evidence |

### Agent System Prompt Receives:
- **Search Rules** — learned query formulation tactics (e.g., "verify exact entity name before querying")
- **Domain Knowledge** — fuzzy-matched entity facts (e.g., cached info about the seller's products)

### Scratchpad:
- Short-term memory that accumulates within a single sample
- Updated after each scrape with extracted "side findings"
- Resets between samples

### Critique:
After solving, a critique model evaluates each answer for `is_correct`, `is_sufficient`, and `confidence`.

---

## 4. Reflection Cycle (Iterative Waves)

The system doesn't just solve once — it iterates:

### Wave 1:
1. Decompose root question → initial sub-questions
2. Solve all leaf nodes in parallel

### Reflection Checkpoints (configurable, default 2):
1. LLM reviews current answers: "Which dimensions are still unexplored?"
2. Recommends new questions to add to the tree
3. New questions are solved in the next wave

### Exploration:
If filtered craft knowledge is too sparse (<300 chars for this domain), the agent runs an **exploration phase** — searching broadly to learn research methodology before solving the actual question.

### Final Synthesis:
After all waves, parent nodes synthesize child answers bottom-up until the root answer is produced.

---

## 5. The 5 Learnable Artifacts

### 5.1 Craft Knowledge (Procedural + Declarative)

**What it stores:** Universal research methodology learnings

```
## Procedural Learnings
Strategy: Triangulate value proposition components across multiple source types
When to use: When building comprehensive understanding of sales processes
Why it works: Combining vendor resources, analyst reports, and academic sources provides balanced views

## Declarative Knowledge
Fact: Enterprise decision-making requires multi-persona value propositions
Domain: Enterprise B2B Sales Methodology
Context: Research identified distinct priorities for Data Officer, Procurement, and IT roles
```

**Filtered per sample:** Relevance matching against seller/customer/products/industry
**Injected into:** Question breakdown (guides decomposition) + SEARCH_MEMORY (agent recall)
**Consolidation:** LLM rewrites all craft entries taking previous consolidated + new batch learnings → merges duplicates, removes entity-specific facts

---

### 5.2 Search Rules (Procedural)

**What it stores:** First-person query formulation rules

```
* I must verify the exact legal entity name before searching
* I should pair "pricing" queries with use-case context, not search alone
* When searching for compliance regulations, always include region/country
```

**Filtered per sample:** Fuzzy match on seller/industry
**Injected into:** React solver at 3 points — query generation, node planning, agent loop
**Consolidation:** TreeOptimizer analyzes per-node search traces → LLM synthesizes updated rules (max 15 bullets)

---

### 5.3 Domain Store (Entity-Specific Facts)

**What it stores:** Cached facts about sellers, products, industries

```json
{
  "seller_information": {"Salesforce": ["cloud-based CRM platform", ...]},
  "product_information": {"Pardot": ["B2B marketing automation", ...]},
  "industry_patterns": {"Financial Services": ["compliance-driven procurement", ...]}
}
```

**Filtered per sample:** Fuzzy string matching on seller/product names
**Injected into:** React solver system prompt (free context the agent can use)
**Consolidation:** Sequential folds — for each successful run, extract accepted Q/A evidence (only `is_correct` + `is_sufficient`), fold into accumulated store


---

## 6. Training Loop

```
For each batch of N samples:
  ┌─────────────────────────────────────────────┐
  │ Phase 1: Solve all samples in parallel       │
  │   - Filter & inject 5 artifacts per sample   │
  │   - Run tree decomposition + ReAct solving   │
  │   - Collect answers, learnings, failures     │
  ├─────────────────────────────────────────────┤
  │ Phase 2: Unsupervised Consolidation          │
  │   - Craft knowledge: rewrite with new delta  │
  │   - Search rules: analyze query traces       │
  │   - Domain store: fold new entity facts      │
  │    │
  ├─────────────────────────────────────────────┤
  │ Phase 3: Batch Scoring                       │
  │   - LLM judge: generated VP vs ground truth  │
  │   - Per-point coverage score (0-5 scale)     │
  ├─────────────────────────────────────────────┤
  │ Checkpoint: Save all 5 artifacts             │
  └─────────────────────────────────────────────┘
```

### Key Design Decisions:
- **Consolidation is a full rewrite** (not append) — LLM sees previous consolidated + new learnings, produces complete updated version
- **Each batch sees previous batch's artifacts** — learning accumulates
- **Sparse craft detection** — if filtered craft <300 chars, triggers exploration to learn methodology first
- **Only high-quality answers enter domain store** — must pass `is_correct` + `is_sufficient` critique

---

## 7. Forward Pass (Inference)

When using trained artifacts on new samples:

1. Load checkpoint (all 5 artifacts from training)
2. For each new sample:
   - Filter artifacts using same relevance functions
   - Inject into ReverseTree
   - Solve (decompose → ReAct → reflect → synthesize)
3. **No consolidation** — artifacts stay fixed
4. Output: value proposition + evidence

---

## 8. Results Summary

### Training Trajectory (80 samples, batch size 10):

| Batch | VP Coverage | Searches | URLs Scraped | Duration |
|-------|------------|----------|-------------|----------|
| B1 | 0.533 | 226 | 73 | 5682s |
| B2 | 0.567 | 190 | 57 | 4587s |
| B3 | 0.604 | 176 | 56 | 4709s |
| B4 | 0.547 | 151 | 55 | 4853s |
| B5 | 0.602 | 199 | 54 | 6087s |
| B6 | 0.617 | 153 | 43 | 5400s |
| B7 | 0.528 | 126 | 39 | 5682s |
| B8 | 0.657 | 138 | 45 | 4587s |

**Key findings:**
- Score improves B1→B8: +23.3% (0.533 → 0.657)
- Searches drop: -39% (226 → 138)
- URLs scraped drop: -38% (73 → 45)
- Agent learns to be both better AND more efficient
- Domain store is the strongest individual learning signal (+11.2% when entity facts available)

---

## 9. Architecture Diagram

```
                    ┌──────────────────┐
                    │   Input Sample    │
                    │ seller, customer, │
                    │ products, date    │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Filter & Inject  │
                    │   5 Artifacts     │
                    └────────┬─────────┘
                             │
              ┌──────────────▼──────────────┐
              │     Question Decomposition   │
              │  ← craft │
              └──────────────┬──────────────┘
                             │
                    ┌────────▼─────────┐
                    │  Wave 1: Solve    │
                    │  Leaf Nodes       │
                    │  (ReAct Agent)    │
                    │  ← rules, domain  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │   Reflection:     │
                    │   What's missing? │
                    │   Add new Qs      │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Wave 2+: Solve   │
                    │  New Questions     │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Bottom-up        │
                    │  Synthesis        │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Value Proposition│
                    │  + Evidence       │
                    └──────────────────┘

         ┌──────── Training Only ────────┐
         │                               │
         │  Score → Consolidate →        │
         │  Update 5 Artifacts →         │
         │  Checkpoint                   │
         └───────────────────────────────┘
```
