# HW4 test examples

Fixed rule on the 1,863 test pairs, using the app's primary model: the most confident correct switch and stay, the most confident missed switcher and false alarm, and the pair where the HW2 and HW4 models disagree most.

## Correct switch (most confident)

- Debate: Giving Murderers the Death Sentence should be illegal (`dd682ee0858599`)
- Voter: `pcmbrown`, recorded PRO -> CON
- Switch probability: HW2 MLP (baseline) 0.996; HW3 global issue attention 0.997; HW4 Siamese belief encoder (pretrained, frozen) 0.998
- Voter answered 17 of 48 issues; hand-built relative dissonance n/a (no shared answered issue with one debater)
- Learned similarity: backed +0.48, opposing +0.00, learned dissonance -0.48

## Correct stay (most confident)

- Debate: Obama will not be our next President (`944fc88009a615`)
- Voter: `s0m31john`, recorded CON -> CON
- Switch probability: HW2 MLP (baseline) 0.005; HW3 global issue attention 0.003; HW4 Siamese belief encoder (pretrained, frozen) 0.020
- Voter answered 26 of 48 issues; hand-built relative dissonance n/a (no shared answered issue with one debater)
- Learned similarity: backed +0.07, opposing +0.00, learned dissonance -0.07

## Missed switcher (most confident)

- Debate: Gay Marraige Should Be Allowed. (`12686b10b02c1b`)
- Voter: `jat93`, recorded CON -> PRO
- Switch probability: HW2 MLP (baseline) 0.028; HW3 global issue attention 0.012; HW4 Siamese belief encoder (pretrained, frozen) 0.021
- Voter answered 23 of 48 issues; hand-built relative dissonance -1.57
- Learned similarity: backed +0.67, opposing +0.12, learned dissonance -0.55

## False alarm (most confident)

- Debate: George Bush Was a Good President (`84b898d5eec006`)
- Voter: `pcmbrown`, recorded CON -> CON
- Switch probability: HW2 MLP (baseline) 0.967; HW3 global issue attention 0.981; HW4 Siamese belief encoder (pretrained, frozen) 0.979
- Voter answered 17 of 48 issues; hand-built relative dissonance n/a (no shared answered issue with one debater)
- Learned similarity: backed +0.00, opposing -0.23, learned dissonance -0.23

## Largest HW2–HW4 disagreement

- Debate: Late term abortion is morally correct in every situation (`2cc4f3477030d0`)
- Voter: `cstidham`, recorded PRO -> PRO
- Switch probability: HW2 MLP (baseline) 0.754; HW3 global issue attention 0.686; HW4 Siamese belief encoder (pretrained, frozen) 0.221
- Voter answered 38 of 48 issues; hand-built relative dissonance n/a (no shared answered issue with one debater)
- Learned similarity: backed -0.19, opposing +0.00, learned dissonance +0.19
