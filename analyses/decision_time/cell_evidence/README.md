# Cell development evidence

Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay  
Journal of Intelligent & Robotic Systems  
Minsu Jo, Namhyun Yoo, Beomseok Kim, Hoansuk Choi and Jinhong Yang  
Corresponding author: Namhyun Yoo, Kyungnam University, Changwon-si, Gyeongsangnam-do, Republic of Korea, hyun43@kyungnam.ac.kr

Extract the directory and run `python -I -B verify.py` in this directory. Python's standard library is sufficient. The resulting counts are compared with `results.json`. Seven or eight decimal places in the paper reflect rounding of the underlying recorded values.

`records.json` contains the 96 first-decision sampling records, the three layout and physical-seed rosters, the two candidate-epoch development scores and the decision-level count of available motion forecasts. Source digests identify the development-only records from which these fields were extracted. The output distinguishes log probabilities before sampling transforms from log probabilities after nucleus filtering. The probability at temperature 0.8 before nucleus filtering is bounded analytically from the recorded raw selected-token probability; the full vocabulary vectors are unavailable.

The four transport sampling draws in each layout and condition belong to the preceding mobile-only transport diagnostic. Its recorded scorecard is identified under `source_sha256.transport_scorecard`. Its local delivery and stop criteria differ from the integrated cell criteria. The code checks the aggregates represented in the compact records. Full actor requests, weights and scene assets are held separately.
