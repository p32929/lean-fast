/-
  Lossless speed-up: draft-and-verify (speculative) decoding gives EXACTLY the model's own output.

  `f ctx` is the model's greedy next token. `gen f ctx n` is normal decoding: n tokens, one at a time.
  A drafter (any function at all, even a bad or random one) proposes tokens; one verify pass of the
  model checks them; we keep the longest prefix the model agrees with, plus the model's own next token.

  Main theorem `spec_exact`: whatever the drafter does, the output equals normal decoding.
  Speed comes only from checking several drafted tokens in one model pass (≈ the cost of one token,
  because decode is memory-bound); correctness never depends on the drafter.
-/

variable {T : Type} [DecidableEq T]
set_option linter.unusedSectionVars false

/-- Normal greedy decoding. -/
def gen (f : List T → T) : List T → Nat → List T
  | _, 0 => []
  | ctx, n + 1 => f ctx :: gen f (ctx ++ [f ctx]) n

/-- Longest prefix of the draft that the model itself would have produced. -/
def accept (f : List T → T) : List T → List T → List T
  | _, [] => []
  | ctx, d :: ds => if f ctx = d then d :: accept f (ctx ++ [d]) ds else []

/-- One verify step: accepted draft tokens, then the model's own next token (always ≥ 1 token). -/
def step (f : List T → T) (ctx draft : List T) : List T :=
  accept f ctx draft ++ [f (ctx ++ accept f ctx draft)]

/-- Speculative decoding with drafter `dr`, run for `k` verify steps. -/
def spec (f : List T → T) (dr : List T → List T) : Nat → List T → List T
  | 0, _ => []
  | k + 1, ctx => step f ctx (dr ctx) ++ spec f dr k (ctx ++ step f ctx (dr ctx))

theorem length_gen (f : List T → T) (ctx : List T) (n : Nat) : (gen f ctx n).length = n := by
  induction n generalizing ctx with
  | zero => rfl
  | succ n ih => simp [gen, ih]

theorem gen_add (f : List T → T) (ctx : List T) (m n : Nat) :
    gen f ctx (m + n) = gen f ctx m ++ gen f (ctx ++ gen f ctx m) n := by
  induction m generalizing ctx with
  | zero => simp [gen]
  | succ m ih =>
    rw [Nat.succ_add]
    simp [gen, ih, List.append_assoc]

/-- One verify step emits exactly the next (accepted + 1) tokens of normal decoding. -/
theorem step_eq_gen (f : List T → T) (ctx draft : List T) :
    step f ctx draft = gen f ctx ((accept f ctx draft).length + 1) := by
  induction draft generalizing ctx with
  | nil => simp [step, accept, gen]
  | cons d ds ih =>
    by_cases h : f ctx = d
    · subst h
      have hl : (accept f ctx (f ctx :: ds)).length = (accept f (ctx ++ [f ctx]) ds).length + 1 := by
        simp [accept]
      calc step f ctx (f ctx :: ds) = f ctx :: step f (ctx ++ [f ctx]) ds := by
            simp [step, accept, List.append_assoc]
        _ = f ctx :: gen f (ctx ++ [f ctx]) ((accept f (ctx ++ [f ctx]) ds).length + 1) := by rw [ih]
        _ = gen f ctx ((accept f ctx (f ctx :: ds)).length + 1) := by rw [hl]; rfl
    · simp [step, accept, h, gen]

/-- Every verify step makes progress, and the whole output is a prefix of normal decoding. -/
theorem spec_eq_gen (f : List T → T) (dr : List T → List T) (k : Nat) (ctx : List T) :
    ∃ n, k ≤ n ∧ spec f dr k ctx = gen f ctx n := by
  induction k generalizing ctx with
  | zero => exact ⟨0, Nat.le_refl _, rfl⟩
  | succ k ih =>
    obtain ⟨n, hn, h⟩ := ih (ctx ++ step f ctx (dr ctx))
    refine ⟨(accept f ctx (dr ctx)).length + 1 + n, by omega, ?_⟩
    simp only [spec, h, gen_add, ← step_eq_gen]

/-- MAIN THEOREM: after at most N verify steps, the first N tokens are exactly normal decoding's,
    for ANY drafter. Lossless by construction. -/
theorem spec_exact (f : List T → T) (dr : List T → List T) (N : Nat) (ctx : List T) :
    (spec f dr N ctx).take N = gen f ctx N := by
  obtain ⟨n, hn, h⟩ := spec_eq_gen f dr N ctx
  have : n = N + (n - N) := by omega
  rw [h, this, gen_add, List.take_left' (length_gen f ctx N)]

/-! ### Exact argmax from approximate scores
  The verify pass gets fast approximate logits `a` (batched kernel) whose distance to the exact logits `e`
  (single-token kernel) is at most δ. Any token whose approximate logit is more than 2δ below another's
  cannot be the exact argmax, so only the few survivors need exact recomputation. -/

theorem filter_safe (a e : Nat → Int) (δ : Int)
    (h : ∀ v, a v - δ ≤ e v ∧ e v ≤ a v + δ) (u w : Nat) (hu : a u + 2 * δ < a w) :
    e u < e w := by
  have := h u; have := h w; omega

/-- So the exact argmax over the full vocabulary equals the exact argmax over the survivors. -/
theorem survivor_contains_argmax (a e : Nat → Int) (δ : Int)
    (h : ∀ v, a v - δ ≤ e v ∧ e v ≤ a v + δ) (best u : Nat)
    (hbest : ∀ v, e v ≤ e best) (amax : Int) (hu : a u = amax) :
    amax - 2 * δ ≤ a best := by
  have := h u; have := h best; have := hbest u; omega

-- Tiny check: a "model" that counts up, and a drafter that guesses wrong half of the time.
def countUp (ctx : List Nat) : Nat := ctx.length
def badDraft (ctx : List Nat) : List Nat := [ctx.length, ctx.length + 5, 0]
#eval ((spec countUp badDraft 6 [7]).take 6, gen countUp [7] 6)   -- both [1,2,3,4,5,6]
