# Speaker Script

**Adaptive Evidence Selection in Multimodal Fact-Checking Under Retrieval and Calibration Constraints**

Sabbir Hossain

**Target finish: 7:40. Hard stop: 8:00.**

Aim for about 110 words per minute and leave short pauses for the charts. Start Slide 6 around 4:10 and the closing slide around 6:52.

## Slide 1 — Title and opening (0:00–0:36)

Hello, my name is Sabbir Hossain. This study asks how a fact-checking system can choose a short evidence list and use it to reach a verdict. We tested several ways of choosing that evidence. The clearest result was that adjusting the scores gave us a much shorter list and better matches to the original sources on one of our two datasets.

## Slide 2 — Why fact-checkers need a short evidence list (0:36–1:20)

Take the claim on this slide. It says a flood photo was taken today. Imagine the original news page gives the date as 2019. If that page never makes it into the search results, it’s out of reach. If the system finds the page but keeps text that leaves out the date, it loses the detail that could settle the claim.

We measured what the search found and what the system kept as separate steps.

## Slide 3 — Same candidates, different selection rules (1:20–2:32)

Follow the solid arrows from left to right. The system starts with a claim and ranks related text and images. It then freezes the list, meaning every method gets the same options. Next, it scores each item. Calibration adjusts those scores to reflect how likely each item is to match the known evidence.

The system then chooses what to keep. Thresholding uses a cutoff. Expected F1 compares list lengths to balance accurate matches with coverage.

The dashed arrows show how we checked the results. We measured what the search found, which sources the system kept, and whether the text matched in meaning. Finally, the same verifier used the selected items’ scores and list size to predict a verdict, such as supported or refuted.

## Slide 4 — Retrieval set the ceiling (2:32–3:23)

This chart shows what was available before the system picked anything. On AVerImaTeC, none of the listed sources made it into the results for ninety-one of the one hundred and fifty-two claims. The results included some of the sources for forty-two claims and all of them for nineteen.

About six in ten claims started with zero chance of an exact source match. On MOCHEG, a small change in ranking raised the best possible evidence score. Better search can give the selector more to work with.

## Slide 5 — Nearly the same F1 with 31% fewer items (3:23–4:10)

Here’s what worked on MOCHEG. Expected F1 kept about three point six items per claim. The cutoff method kept about five point three. That’s thirty-one percent fewer items.

Evidence F1 combines how many of the chosen items matched and how much of the known evidence was found. On a scale of zero to one hundred, the cutoff method scored about eighteen point six and expected F1 scored about eighteen point two. That’s a small drop for a much shorter list.

## Slide 6 — Calibration improved the shorter list (4:10–5:05)

On AVerImaTeC, we kept the expected F1 rule the same and changed the scores it received. With raw scores, it returned about ten items. With calibrated scores, it returned about three. At the same time, its F1 score for matching the exact sources went from about five to about ten out of one hundred.

The gain was five point three two points. Even the low end of our statistical estimate showed a gain. This was the clearest success in our study. The system returned fewer items and matched the listed sources better.

## Slide 7 — Smaller sets missed more reference evidence (5:05–6:04)

A different news article can report the same fact. We used Gemma to check whether the selected text conveyed the same information as the listed evidence.

With calibrated scores, a greater share of the items the system picked matched in meaning. That’s higher precision. The lists covered less of the known evidence overall, so recall fell from about seventeen percent to nine percent. Gemma also found matches in five hundred and twenty-five lists that shared no exact source with the listed evidence. This check used one model and looked at text. It shows why we measure source matches and matches in meaning.

## Slide 8 — The switch led on MOCHEG evidence F1 (6:04–6:52)

We also tested a switch. It estimates how likely it is that the search results contain all the listed evidence. When that seems likely, it uses expected F1. Otherwise it uses the cutoff rule.

On MOCHEG, the switch had the highest average evidence F1. The lead was small, and the results were too uncertain to call it a clear win. On AVerImaTeC, the cutoff rule scored higher on verdicts. We checked verdicts separately to see whether gains in evidence carried through to the final decision.

## Slide 9 — Report the evidence behind the verdict (6:52–7:40)

The takeaway is that we can make the evidence list shorter and measure what that change buys us. On MOCHEG, expected F1 kept nearly the same evidence score with about a third fewer items. On AVerImaTeC, calibration gave us a shorter list with better exact-source matches, alongside a drop in recall.

A useful next step is to compare the two score versions at the same list length. That would help us see which gains come from choosing better items. Thank you.
