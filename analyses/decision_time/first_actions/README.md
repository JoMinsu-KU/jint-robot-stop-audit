# First manipulation and continuation endpoints

Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay  
Journal of Intelligent & Robotic Systems  
Minsu Jo, Namhyun Yoo, Beomseok Kim, Hoansuk Choi and Jinhong Yang  
Corresponding author: Namhyun Yoo, Kyungnam University, Republic of Korea (hyun43@kyungnam.ac.kr)

Extract this archive and run python -I -B verify_endpoints.py. The script uses Python's standard library.
Four forced object picks were originally executed at each of 106 stopping decisions. Each branch then
continued under the reference controller until a terminal event. The raw JSON stores the endpoint of
the first manipulation in the first receipt and the endpoint of the whole continuation separately.
The published stop roster records the latter alongside the first receipt's observation digest and
outcome. Comparing those two endpoints distinguishes a pick returning before the deadline from a
subsequent controller exhausting its budget. This check measures previously executed actions. A
first manipulation failing to complete is insufficient to exclude all admissible continuations.

Historical file names are retained so that their hashes can be verified. The original manifest lists
530 branches; the 424 manipulation-first branches are the population for this report. The remaining
106 observation-first branches are outside this specific comparison. The JSONs include numeric
simulator state identifiers and tool receipts. The archive includes no model weights or scene assets.
