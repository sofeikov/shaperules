import ShaperulesProofs

open ShaperulesProofs.Deciding

private def parseNat (tok : String) : Except String Nat :=
  match tok.toNat? with
  | some n => .ok n
  | none => .error s!"expected Nat, got '{tok}'"

private def parseInt (tok : String) : Except String Int :=
  match tok.toInt? with
  | some i => .ok i
  | none => .error s!"expected Int, got '{tok}'"

private def takeTok : List String → Except String (String × List String)
  | t :: rest => .ok (t, rest)
  | [] => .error "unexpected end of input"

partial def parseAtom (toks : List String) : Except String (Atom × List String) := do
  let (tag, r0) ← takeTok toks
  match tag with
  | "V" =>
    let (s, r1) ← takeTok r0
    let x ← parseNat s
    return (.var x, r1)
  | "F" =>
    let (sd, r1) ← takeTok r0
    let d ← parseNat sd
    let (inner, r2) ← parseForm r1
    return (.floor inner d, r2)
  | other => .error s!"expected atom tag V|F, got '{other}'"

where
  parseMono (toks : List String) : Except String (Mono × List String) := do
    let (tag, r0) ← takeTok toks
    match tag with
    | "O" => return (.one, r0)
    | "C" =>
      let (a, r1) ← parseAtom r0
      let (rest, r2) ← parseMono r1
      return (.cons a rest, r2)
    | other => .error s!"expected mono tag O|C, got '{other}'"

  parseForm (toks : List String) : Except String (PolyForm × List String) := do
    let (tag, r0) ← takeTok toks
    match tag with
    | "Z" => return (.zero, r0)
    | "T" =>
      let (sc, r1) ← takeTok r0
      let c ← parseInt sc
      let (m, r2) ← parseMono r1
      let (rest, r3) ← parseForm r2
      return (.term m c rest, r3)
    | other => .error s!"expected form tag Z|T, got '{other}'"

private def parseForms (n : Nat) (toks : List String) : Except String (List PolyForm × List String) := do
  let mut acc : List PolyForm := []
  let mut cur := toks
  for _ in [:n] do
    let (f, rest) ← parseAtom.parseForm cur
    acc := f :: acc
    cur := rest
  return (acc.reverse, cur)

private def parseNatIntPairs (n : Nat) (toks : List String) :
    Except String (List (Nat × Int) × List String) := do
  let mut acc : List (Nat × Int) := []
  let mut cur := toks
  for _ in [:n] do
    let (sa, r1) ← takeTok cur
    let (sb, r2) ← takeTok r1
    let a ← parseNat sa
    let b ← parseInt sb
    acc := (a, b) :: acc
    cur := r2
  return (acc.reverse, cur)

private def parseNatNatPairs (n : Nat) (toks : List String) :
    Except String (List (Nat × Nat) × List String) := do
  let mut acc : List (Nat × Nat) := []
  let mut cur := toks
  for _ in [:n] do
    let (sa, r1) ← takeTok cur
    let (sb, r2) ← takeTok r1
    let a ← parseNat sa
    let b ← parseNat sb
    acc := (a, b) :: acc
    cur := r2
  return (acc.reverse, cur)

private def parseSidePayload (knownFlag : Nat) (rest : List String) :
    Except String (List PolyForm × List PolyForm × Answer × Compares) := do
  let (snSizes, r1) ← takeTok rest
  let nSizes ← parseNat snSizes
  let (sizes, r2) ← parseForms nSizes r1
  let (snDom, r3) ← takeTok r2
  let nDom ← parseNat snDom
  let (domain, r4) ← parseForms nDom r3
  let (snClaim, r5) ← takeTok r4
  let nClaim ← parseNat snClaim
  let (claim, r6) ← parseForms nClaim r5
  let (snBelow, r7) ← takeTok r6
  let nBelow ← parseNat snBelow
  let (below, r8) ← parseNatIntPairs nBelow r7
  let (snDiv, r9) ← takeTok r8
  let nDiv ← parseNat snDiv
  let (divs, _) ← parseNatNatPairs nDiv r9
  let answer : Answer :=
    if knownFlag == 1 then .known (claim.map some) else .refused 0
  let cmp : Compares := { below := below, divisor := divs, equal := [] }
  return (sizes, domain, answer, cmp)

partial def parsePolyAxisExpr (toks : List String) : Except String (PolyAxisExpr × List String) := do
  let (tag, r0) ← takeTok toks
  match tag with
  | "K" =>
    let (sc, r1) ← takeTok r0
    let c ← parseInt sc
    return (.const c, r1)
  | "A" =>
    let (si, r1) ← takeTok r0
    let (sa, r2) ← takeTok r1
    let (sb, r3) ← takeTok r2
    let i ← parseNat si
    let a ← parseInt sa
    let b ← parseInt sb
    return (.axisFloor i a b, r3)
  | "P" =>
    let (e1, r1) ← parsePolyAxisExpr r0
    let (e2, r2) ← parsePolyAxisExpr r1
    return (.add e1 e2, r2)
  | "M" =>
    let (e1, r1) ← parsePolyAxisExpr r0
    let (e2, r2) ← parsePolyAxisExpr r1
    return (.mul e1 e2, r2)
  | other => .error s!"expected poly axis tag K|A|P|M, got '{other}'"

private def handleLine (line : String) : Except String String := do
  let toks := (line.trim.split (· == ' ')).filter (· != "")
  match toks with
  | [] => return ""
  | "period" :: rest =>
    let (f, _) ← parseAtom.parseForm rest
    return toString (periodForm f)
  | "degree" :: sx :: rest =>
    let x ← parseNat sx
    let (f, _) ← parseAtom.parseForm rest
    return toString (degreeForm x f)
  | "constant" :: rest =>
    let (f, _) ← parseAtom.parseForm rest
    return toString (constant f)
  | "threshold" :: sc :: rest =>
    let c ← parseInt sc
    let (f, _) ← parseAtom.parseForm rest
    return toString (threshold f c)
  | "never_equal" :: rest =>
    let (f, _) ← parseAtom.parseForm rest
    return if neverEqual f then "true" else "false"
  | "poly_axis_deg" :: sx :: rest =>
    let x ← parseNat sx
    let (snSizes, r1) ← takeTok rest
    let nSizes ← parseNat snSizes
    let (sizes, r2) ← parseForms nSizes r1
    let (expr, _) ← parsePolyAxisExpr r2
    return toString (polyAxisDegree sizes x expr)
  | "side" :: sx :: szeros :: sknown :: rest =>
    let x ← parseNat sx
    let zeros ← parseNat szeros
    let knownFlag ← parseNat sknown
    let (sizes, domain, answer, cmp) ← parseSidePayload knownFlag rest
    return toString (computeSide sizes domain answer cmp x zeros)
  | "side_poly" :: sx :: szeros :: sknown :: soutdeg :: rest =>
    let x ← parseNat sx
    let zeros ← parseNat szeros
    let knownFlag ← parseNat sknown
    let outDeg ← parseNat soutdeg
    let (sizes, domain, answer, cmp) ← parseSidePayload knownFlag rest
    return toString (computeSidePoly sizes domain answer cmp x zeros outDeg)
  | cmd :: _ => .error s!"unknown command '{cmd}'"

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let mut line ← stdin.getLine
  while !line.isEmpty do
    if !line.trim.isEmpty then
      match handleLine line with
      | .ok out =>
        stdout.putStrLn out
        stdout.flush
      | .error err => throw (IO.userError err)
    line ← stdin.getLine
