/-
  Lossless speed-up: draft-and-verify (speculative) decoding gives EXACTLY the model's own output.

  `f ctx` is the model's greedy next token. `gen f ctx n` is normal decoding: n tokens, one at a time.
  A drafter (any function at all, even a bad or random one) proposes tokens; one verify pass of the
  model checks them; we keep the longest prefix the model agrees with, plus the model's own next token.

  Main theorem `spec_exact`: whatever the drafter does, the output equals normal decoding.
  `specTree_exact`: same for guessing a whole tree of alternatives per pass.
  `filter_safe`: exact argmax from approximate scores (certified word-scoring).
  `dec_enc_block`: 12-bit weight packing returns the original weights exactly.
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

/-! ### Tree guessing: check several alternative guesses in ONE pass, keep the longest match
  `brs` are guessed branches (e.g. what a small model AND copied text both suggest). The verify pass gives
  the model's own choice after every prefix of every branch; we keep the longest accepted prefix. -/

/-- the longer of two lists (first one on ties) -/
def longer (a b : List T) : List T := if b.length > a.length then b else a

/-- longest accepted prefix among all branches -/
def bestAccept (f : List T → T) (ctx : List T) (brs : List (List T)) : List T :=
  (brs.map (accept f ctx)).foldl longer []

def stepTree (f : List T → T) (ctx : List T) (brs : List (List T)) : List T :=
  bestAccept f ctx brs ++ [f (ctx ++ bestAccept f ctx brs)]

/-- the kept prefix is the accepted prefix of one particular branch (or of the empty guess) -/
theorem bestAccept_is_accept (f : List T → T) (ctx : List T) (brs : List (List T)) :
    ∃ b, bestAccept f ctx brs = accept f ctx b := by
  unfold bestAccept
  suffices h : ∀ (l : List (List T)) (acc : List T), (∃ b, acc = accept f ctx b) →
      ∃ b, (l.map (accept f ctx)).foldl longer acc = accept f ctx b from h brs [] ⟨[], by simp [accept]⟩
  intro l
  induction l with
  | nil => intro acc h; simpa using h
  | cons c cs ih =>
    intro acc hacc
    simp only [List.map_cons, List.foldl_cons]
    apply ih
    unfold longer
    split
    · exact ⟨c, rfl⟩
    · exact hacc

/-- One tree-verify step emits exactly the next tokens of normal decoding. -/
theorem stepTree_eq_gen (f : List T → T) (ctx : List T) (brs : List (List T)) :
    ∃ n, stepTree f ctx brs = gen f ctx n := by
  obtain ⟨b, hb⟩ := bestAccept_is_accept f ctx brs
  exact ⟨(accept f ctx b).length + 1, by rw [stepTree, hb]; exact step_eq_gen f ctx b⟩

def specTree (f : List T → T) (dr : List T → List (List T)) : Nat → List T → List T
  | 0, _ => []
  | k + 1, ctx => stepTree f ctx (dr ctx) ++ specTree f dr k (ctx ++ stepTree f ctx (dr ctx))

theorem stepTree_length (f : List T → T) (ctx : List T) (brs : List (List T)) :
    1 ≤ (stepTree f ctx brs).length := by simp [stepTree]

theorem specTree_eq_gen (f : List T → T) (dr : List T → List (List T)) (k : Nat) (ctx : List T) :
    ∃ n, k ≤ n ∧ specTree f dr k ctx = gen f ctx n := by
  induction k generalizing ctx with
  | zero => exact ⟨0, Nat.le_refl _, rfl⟩
  | succ k ih =>
    obtain ⟨n, hn, h⟩ := ih (ctx ++ stepTree f ctx (dr ctx))
    obtain ⟨m, hm⟩ := stepTree_eq_gen f ctx (dr ctx)
    have hlen := stepTree_length f ctx (dr ctx)
    rw [hm, length_gen] at hlen
    refine ⟨m + n, by omega, ?_⟩
    show stepTree f ctx (dr ctx) ++ specTree f dr k (ctx ++ stepTree f ctx (dr ctx)) = gen f ctx (m + n)
    rw [h, hm, gen_add]

/-- MAIN THEOREM (trees): tree guessing gives exactly normal decoding, for ANY branches. -/
theorem specTree_exact (f : List T → T) (dr : List T → List (List T)) (N : Nat) (ctx : List T) :
    (specTree f dr N ctx).take N = gen f ctx N := by
  obtain ⟨n, hn, h⟩ := specTree_eq_gen f dr N ctx
  have : n = N + (n - N) := by omega
  rw [h, this, gen_add, List.take_left' (length_gen f ctx N)]

/-! ### Lossless 12-bit weight packing
  A BF16 weight is w = 256·hi + lo (hi = sign + 7 exponent bits, lo = last exponent bit + mantissa).
  In a block, the few distinct `hi` values go in a small table; each weight stores (index of hi, lo).
  Decoding gives back w exactly whenever its hi is in the table, which the packer checks for every
  weight of the block (otherwise the block is stored raw). -/

def enc (tbl : List Nat) (w : Nat) : Nat × Nat := (tbl.idxOf (w / 256), w % 256)
def dec (tbl : List Nat) (e : Nat × Nat) : Nat := 256 * tbl.getD e.1 0 + e.2

theorem dec_enc (tbl : List Nat) (w : Nat) (h : w / 256 ∈ tbl) : dec tbl (enc tbl w) = w := by
  have hi : tbl.idxOf (w / 256) < tbl.length := List.idxOf_lt_length_of_mem h
  have hg : tbl.getD (tbl.idxOf (w / 256)) 0 = w / 256 := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some, List.getElem_idxOf hi]
  simp only [dec, enc, hg]
  omega

theorem dec_enc_block (tbl : List Nat) (ws : List Nat) (h : ∀ w ∈ ws, w / 256 ∈ tbl) :
    (ws.map (enc tbl)).map (dec tbl) = ws := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.map_cons, dec_enc tbl w (h w (by simp)), ih (fun x hx => h x (by simp [hx]))]

-- Tiny check: a "model" that counts up, and a drafter that guesses wrong half of the time.
def countUp (ctx : List Nat) : Nat := ctx.length
def badDraft (ctx : List Nat) : List Nat := [ctx.length, ctx.length + 5, 0]
#eval ((spec countUp badDraft 6 [7]).take 6, gen countUp [7] 6)   -- both [1,2,3,4,5,6]
