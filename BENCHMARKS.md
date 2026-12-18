# Mylodon v0.1.0 against llama.cpp: the full run

One overnight run before the release: RTX 4060 Laptop GPU (8 GB, driver 616.64), Intel Core i7-14650HX, Windows 11;
llama.cpp b13368 (official Windows CUDA build). Medians, least and most in brackets:
15 runs an engine for one chat, 6 for first token, 5 for chats at once, 3 for the agent loop and loading, and
1 for JSON schema and GSM8K.
Of 294 tests, 153 were disturbed at every try: 150 by the card slowing for heat, 11 by other programs using the
CPU (8 by both). Heat hit both engines, but not equally (see the README). The last column is Mylodon divided by
llama.cpp: above 1.00x is better for tok/s and right answers, worse for ms, seconds and MiB. How it was run
and what it shows are in the [README](README.md#measured-against-llamacpp).

## Qwen3-4B-Q4_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 78.7 (76.2-78.8) | 82.3 (77.6-82.5) | 0.96x |
| one chat, short prompt: first token ms | 42.3 (35.8-55.8) | 45.5 (30.4-61.7) | 0.93x |
| one chat, long prompt: decode tok/s | 75.3 (68.0-75.4) | 78.1 (71.5-78.4) | 0.96x |
| one chat, long prompt: first token ms | 361.0 (345.9-386.0) | 297.2 (282.5-330.2) | 1.21x |
| 1 chat at once: tok/s | 77.5 (77.1-77.8) | 80.5 (80.1-80.8) | 0.96x |
| 2 chats at once: tok/s | 141.2 (140.5-141.5) | 155.6 (153.8-157.0) | 0.91x |
| 4 chats at once: tok/s | 263.0 (262.4-263.3) | 268.9 (266.4-271.8) | 0.98x |
| 8 chats at once: tok/s | 453.9 (452.5-457.2) | 452.9 (448.5-458.8) | 1.00x |
| 16 chats at once: tok/s | 661.7 (660.3-663.4) | 662.1 (654.3-673.7) | 1.00x |
| ~32-token prompt: first token ms | 51.1 (44.6-55.5) | 41.0 (35.4-45.3) | 1.25x |
| ~128-token prompt: first token ms | 66.8 (57.8-69.2) | 54.6 (43.5-55.6) | 1.22x |
| ~512-token prompt: first token ms | 233.9 (223.9-238.4) | 149.3 (131.5-157.2) | 1.57x |
| ~1000-token prompt: first token ms | 395.1 (381.1-398.3) | 322.1 (271.3-348.5) | 1.23x |
| ~2000-token prompt: first token ms | 766.2 (757.1-773.7) | 613.7 (561.9-624.0) | 1.25x |
| ~4000-token prompt: first token ms | 1,630.6 (1,622.5-1,642.5) | 1,257.3 (1,204.4-1,345.5) | 1.30x |
| ~8000-token prompt: first token ms | 3,869.3 (3,829.2-3,886.7) | 2,807.9 (2,710.6-2,938.8) | 1.38x |
| agent loop, turn 1: first token ms | 502.8 (476.0-510.5) | 361.5 (354.9-451.8) | 1.39x |
| agent loop, turn 2: first token ms | 260.3 (251.3-268.0) | 99.5 (97.4-103.3) | 2.61x |
| agent loop, turn 6: first token ms | 308.8 (308.6-328.2) | 110.2 (99.0-114.6) | 2.80x |
| agent loop, turn 12: first token ms | 434.5 (425.7-442.5) | 115.4 (111.2-124.2) | 3.76x |
| agent loop, all turns: s | 14.75 (14.56-14.85) | 12.14 (12.04-12.17) | 1.22x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 172.6 (172.6-172.6) | 229.1 (229.1-229.1) | 0.75x |
| the same, unconstrained: tok/s | 185.2 (185.2-185.2) | 239.7 (239.7-239.7) | 0.77x |
| GSM8K: right | 170 (170-170) | 170 (170-170) | 1.00x |
| start to first reply: s | 2.27 (1.69-2.83) | 1.72 (1.70-1.80) | 1.32x |
| card memory, one chat of 4,096: MiB | 4,283 (4,278-4,284) | 3,145 (3,139-3,145) | 1.36x |

## Qwen3-4B-Q5_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 69.5 (67.9-70.5) | 72.7 (71.0-72.9) | 0.96x |
| one chat, short prompt: first token ms | 43.1 (32.4-50.3) | 46.3 (30.5-82.7) | 0.93x |
| one chat, long prompt: decode tok/s | 66.5 (66.0-67.9) | 69.6 (69.4-70.0) | 0.95x |
| one chat, long prompt: first token ms | 364.2 (351.3-371.0) | 303.9 (275.2-336.2) | 1.20x |
| 1 chat at once: tok/s | 68.4 (67.8-68.8) | 71.1 (70.7-71.5) | 0.96x |
| 2 chats at once: tok/s | 77.7 (77.1-77.8) | 138.5 (137.5-138.7) | 0.56x |
| 4 chats at once: tok/s | 148.2 (147.6-148.5) | 240.7 (237.8-243.2) | 0.62x |
| 8 chats at once: tok/s | 185.0 (184.3-185.8) | 412.0 (408.3-418.0) | 0.45x |
| 16 chats at once: tok/s | 215.7 (215.4-216.8) | 613.7 (610.1-618.5) | 0.35x |
| ~32-token prompt: first token ms | 45.7 (34.4-48.4) | 45.2 (35.5-46.2) | 1.01x |
| ~128-token prompt: first token ms | 67.9 (51.6-71.0) | 60.1 (45.2-64.5) | 1.13x |
| ~512-token prompt: first token ms | 231.4 (218.5-240.1) | 151.8 (133.3-172.2) | 1.52x |
| ~1000-token prompt: first token ms | 395.2 (391.0-401.6) | 307.4 (284.6-332.0) | 1.29x |
| ~2000-token prompt: first token ms | 767.3 (755.9-776.2) | 628.6 (619.0-644.9) | 1.22x |
| ~4000-token prompt: first token ms | 1,622.5 (1,606.6-1,639.1) | 1,278.4 (1,242.0-1,346.4) | 1.27x |
| ~8000-token prompt: first token ms | 3,835.7 (3,812.0-3,863.2) | 2,883.5 (2,767.3-2,989.3) | 1.33x |
| agent loop, turn 1: first token ms | 511.6 (494.4-517.6) | 366.0 (362.9-381.8) | 1.40x |
| agent loop, turn 2: first token ms | 276.6 (275.2-312.1) | 108.3 (105.6-111.2) | 2.55x |
| agent loop, turn 6: first token ms | 322.6 (304.7-326.7) | 106.0 (93.3-114.0) | 3.04x |
| agent loop, turn 12: first token ms | 435.8 (420.3-444.3) | 116.6 (112.0-125.5) | 3.74x |
| agent loop, all turns: s | 16.37 (15.70-16.40) | 13.37 (12.94-13.44) | 1.22x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 109.8 (109.8-109.8) | 214.4 (214.4-214.4) | 0.51x |
| the same, unconstrained: tok/s | 113.0 (113.0-113.0) | 211.7 (211.7-211.7) | 0.53x |
| GSM8K: right | 177 (177-177) | 174 (174-174) | 1.02x |
| start to first reply: s | 2.30 (2.28-2.31) | 1.90 (1.85-2.01) | 1.21x |
| card memory, one chat of 4,096: MiB | 4,668 (4,666-4,669) | 3,519 (3,519-3,519) | 1.33x |

## Qwen3-4B-Q8_0

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 49.8 (49.7-49.8) | 53.6 (53.4-53.7) | 0.93x |
| one chat, short prompt: first token ms | 46.2 (35.7-59.2) | 46.4 (34.4-77.2) | 1.00x |
| one chat, long prompt: decode tok/s | 48.4 (48.4-48.4) | 52.0 (51.9-52.1) | 0.93x |
| one chat, long prompt: first token ms | 363.5 (351.7-374.1) | 257.6 (232.8-278.2) | 1.41x |
| 1 chat at once: tok/s | 49.0 (46.2-49.2) | 52.8 (48.7-52.9) | 0.93x |
| 2 chats at once: tok/s | 67.1 (63.5-68.0) | 99.6 (95.4-100.8) | 0.67x |
| 4 chats at once: tok/s | 154.6 (144.6-157.1) | 181.1 (179.7-183.3) | 0.85x |
| 8 chats at once: tok/s | 192.6 (188.2-197.6) | 319.5 (303.4-322.5) | 0.60x |
| ~32-token prompt: first token ms | 54.1 (35.2-58.0) | 45.6 (32.2-55.0) | 1.19x |
| ~128-token prompt: first token ms | 61.1 (49.1-75.8) | 55.2 (45.7-68.0) | 1.11x |
| ~512-token prompt: first token ms | 236.1 (222.1-263.4) | 132.9 (127.1-145.5) | 1.78x |
| ~1000-token prompt: first token ms | 400.3 (388.5-405.0) | 271.3 (253.2-289.0) | 1.48x |
| ~2000-token prompt: first token ms | 755.7 (743.7-760.0) | 555.0 (513.5-580.7) | 1.36x |
| ~4000-token prompt: first token ms | 1,586.8 (1,577.8-1,611.7) | 1,164.9 (1,100.8-1,229.0) | 1.36x |
| ~8000-token prompt: first token ms | 3,762.0 (3,706.7-3,771.1) | 2,605.9 (2,520.6-2,714.0) | 1.44x |
| agent loop, turn 1: first token ms | 510.3 (493.3-516.8) | 338.5 (328.5-409.6) | 1.51x |
| agent loop, turn 2: first token ms | 278.9 (277.9-283.4) | 96.2 (90.6-96.4) | 2.90x |
| agent loop, turn 6: first token ms | 323.7 (315.4-329.5) | 102.1 (100.4-104.9) | 3.17x |
| agent loop, turn 12: first token ms | 439.4 (428.8-440.5) | 117.9 (115.0-126.3) | 3.73x |
| agent loop, all turns: s | 20.52 (20.37-20.53) | 16.96 (16.96-16.99) | 1.21x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 112.3 (112.3-112.3) | 162.2 (162.2-162.2) | 0.69x |
| the same, unconstrained: tok/s | 118.3 (118.3-118.3) | 165.4 (165.4-165.4) | 0.72x |
| GSM8K: right | 174 (174-174) | 174 (174-174) | 1.00x |
| start to first reply: s | 3.37 (3.36-3.93) | 2.52 (2.46-2.53) | 1.34x |
| card memory, one chat of 4,096: MiB | 6,109 (6,108-6,109) | 4,847 (4,846-4,847) | 1.26x |

## Llama-3.2-3B-Instruct-Q4_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 98.9 (98.5-99.0) | 107.1 (102.2-107.4) | 0.92x |
| one chat, short prompt: first token ms | 36.2 (24.1-45.1) | 34.4 (17.3-75.7) | 1.05x |
| one chat, long prompt: decode tok/s | 95.2 (95.1-95.3) | 102.6 (102.2-103.0) | 0.93x |
| one chat, long prompt: first token ms | 274.2 (263.3-326.8) | 216.0 (197.0-257.9) | 1.27x |
| 1 chat at once: tok/s | 96.9 (96.7-97.1) | 105.5 (104.6-105.9) | 0.92x |
| 2 chats at once: tok/s | 180.9 (178.6-181.1) | 196.4 (195.1-196.9) | 0.92x |
| 4 chats at once: tok/s | 338.0 (337.2-338.8) | 338.3 (334.6-342.8) | 1.00x |
| 8 chats at once: tok/s | 589.0 (586.8-592.3) | 567.5 (558.7-569.9) | 1.04x |
| 16 chats at once: tok/s | 851.3 (850.0-854.9) | 835.0 (824.1-835.4) | 1.02x |
| ~32-token prompt: first token ms | 34.1 (25.2-40.3) | 28.3 (25.5-37.0) | 1.21x |
| ~128-token prompt: first token ms | 62.1 (58.5-69.7) | 43.3 (30.7-51.1) | 1.44x |
| ~512-token prompt: first token ms | 157.9 (153.8-248.6) | 110.6 (103.5-142.4) | 1.43x |
| ~1000-token prompt: first token ms | 286.8 (277.0-291.4) | 227.9 (201.0-238.3) | 1.26x |
| ~2000-token prompt: first token ms | 529.9 (527.4-539.0) | 438.3 (434.3-445.4) | 1.21x |
| ~4000-token prompt: first token ms | 1,136.8 (1,134.5-1,143.3) | 935.6 (880.6-966.7) | 1.21x |
| ~8000-token prompt: first token ms | 2,721.8 (2,708.4-2,735.9) | 2,092.7 (2,009.4-2,244.7) | 1.30x |
| agent loop, turn 1: first token ms | 360.3 (349.0-366.5) | 248.8 (241.9-354.1) | 1.45x |
| agent loop, turn 2: first token ms | 177.6 (170.5-182.4) | 49.8 (48.4-52.5) | 3.57x |
| agent loop, turn 6: first token ms | 184.0 (170.3-187.1) | 57.7 (51.0-61.4) | 3.19x |
| agent loop, turn 12: first token ms | 187.3 (159.7-191.8) | 70.6 (63.7-70.7) | 2.65x |
| agent loop, all turns: s | 11.27 (11.25-11.40) | 8.92 (8.83-8.96) | 1.26x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 191.0 (191.0-191.0) | 241.0 (241.0-241.0) | 0.79x |
| the same, unconstrained: tok/s | 239.3 (239.3-239.3) | 328.5 (328.5-328.5) | 0.73x |
| GSM8K: right | 148 (148-148) | 151 (151-151) | 0.98x |
| start to first reply: s | 1.68 (1.67-2.78) | 1.66 (1.50-1.68) | 1.01x |
| card memory, one chat of 4,096: MiB | 3,672 (3,672-3,686) | 2,548 (2,548-2,548) | 1.44x |

## gemma-3-4b-it-Q4_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 42.1 (41.7-42.2) | 80.8 (78.7-81.2) | 0.52x |
| one chat, short prompt: first token ms | 56.3 (48.8-62.8) | 62.4 (46.0-80.2) | 0.90x |
| one chat, long prompt: decode tok/s | 41.2 (40.2-41.3) | 78.1 (76.7-78.3) | 0.53x |
| one chat, long prompt: first token ms | 615.2 (601.0-623.3) | 287.0 (250.1-337.9) | 2.14x |
| 1 chat at once: tok/s | 41.4 (41.1-41.6) | 77.8 (77.2-78.5) | 0.53x |
| 2 chats at once: tok/s | 40.3 (40.1-40.4) | 145.8 (143.4-147.9) | 0.28x |
| 4 chats at once: tok/s | 40.4 (40.3-40.4) | 245.9 (242.7-251.7) | 0.16x |
| 8 chats at once: tok/s | 40.4 (40.3-40.4) | 399.0 (396.9-400.7) | 0.10x |
| 16 chats at once: tok/s | 40.3 (40.3-40.4) | 559.7 (554.1-566.3) | 0.07x |
| ~32-token prompt: first token ms | 53.8 (40.3-58.2) | 63.9 (55.0-73.8) | 0.84x |
| ~128-token prompt: first token ms | 84.6 (76.1-88.1) | 75.9 (62.1-79.1) | 1.12x |
| ~512-token prompt: first token ms | 429.7 (424.5-434.5) | 165.3 (141.2-195.4) | 2.60x |
| ~1000-token prompt: first token ms | 666.1 (663.7-676.2) | 318.3 (301.0-327.7) | 2.09x |
| ~2000-token prompt: first token ms | 1,799.9 (1,786.4-1,812.8) | 570.9 (554.7-604.5) | 3.15x |
| ~4000-token prompt: first token ms | 4,245.6 (4,214.9-4,264.2) | 1,052.3 (996.9-1,164.9) | 4.03x |
| ~8000-token prompt: first token ms | 9,652.1 (9,600.6-9,721.2) | 1,965.1 (1,945.6-2,014.0) | 4.91x |
| agent loop, turn 1: first token ms | 1,151.4 (1,143.4-1,164.5) | 453.7 (388.7-488.6) | 2.54x |
| agent loop, turn 2: first token ms | 895.2 (876.8-902.8) | 188.8 (188.1-209.3) | 4.74x |
| agent loop, turn 6: first token ms | 630.6 (618.2-630.7) | 210.7 (202.6-223.1) | 2.99x |
| agent loop, turn 12: first token ms | 464.9 (463.5-1,137.5) | 209.8 (201.2-211.3) | 2.22x |
| agent loop, all turns: s | 28.68 (28.46-28.98) | 12.90 (12.69-12.97) | 2.22x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 30.9 (30.9-30.9) | 176.8 (176.8-176.8) | 0.17x |
| the same, unconstrained: tok/s | 33.3 (33.3-33.3) | 212.4 (212.4-212.4) | 0.16x |
| GSM8K: right | 167 (167-167) | 169 (169-169) | 0.99x |
| start to first reply: s | 2.36 (2.34-2.38) | 1.71 (1.68-1.94) | 1.38x |
| card memory, one chat of 4,096: MiB | 4,796 (4,792-4,796) | 2,814 (2,814-2,815) | 1.70x |

## Phi-3.5-mini-instruct-Q4_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 14.5 (14.2-14.9) | 90.5 (90.2-90.9) | 0.16x |
| one chat, short prompt: first token ms | 40.4 (30.8-52.1) | 51.6 (42.1-63.9) | 0.78x |
| one chat, long prompt: decode tok/s | 5.9 (5.8-6.0) | 78.2 (77.9-78.3) | 0.08x |
| one chat, long prompt: first token ms | 722.4 (696.5-733.3) | 381.7 (286.7-400.0) | 1.89x |
| 1 chat at once: tok/s | 81.7 (81.6-82.2) | 88.2 (87.9-88.3) | 0.93x |
| 2 chats at once: tok/s | 81.3 (81.1-81.6) | 163.9 (161.8-164.2) | 0.50x |
| 4 chats at once: tok/s | 81.2 (80.8-81.5) | 282.5 (281.2-282.9) | 0.29x |
| 8 chats at once: tok/s | 81.0 (80.9-81.1) | 451.2 (449.4-455.7) | 0.18x |
| ~32-token prompt: first token ms | 43.4 (36.6-44.8) | 38.4 (27.9-47.3) | 1.13x |
| ~128-token prompt: first token ms | 96.9 (90.3-104.1) | 69.2 (60.9-74.7) | 1.40x |
| ~512-token prompt: first token ms | 410.8 (405.1-418.1) | 187.7 (154.0-243.5) | 2.19x |
| ~1000-token prompt: first token ms | 731.8 (709.6-750.5) | 368.4 (339.4-404.2) | 1.99x |
| ~2000-token prompt: first token ms | 1,794.0 (1,767.8-1,826.7) | 750.2 (698.0-815.0) | 2.39x |
| ~4000-token prompt: first token ms | failed | 1,658.2 (1,538.4-1,752.9) |  |
| ~8000-token prompt: first token ms | failed | 4,072.9 (3,758.8-4,311.3) |  |
| agent loop, turn 1: first token ms | 1,102.7 (1,068.1-1,116.2) | 425.8 (417.7-448.3) | 2.59x |
| agent loop, turn 2: first token ms | 785.7 (774.3-800.9) | 106.2 (91.5-113.7) | 7.40x |
| agent loop, turn 6: first token ms | 1,009.6 (993.8-1,025.2) | 124.0 (122.4-134.4) | 8.14x |
| agent loop, turn 12: first token ms | failed | 151.7 (125.0-157.5) |  |
| agent loop, all turns: s | failed | 14.30 (14.26-14.60) |  |
| JSON schema: valid replies | 300 (300-300) | 0 (0-0) |  |
| JSON schema: tok/s | 75.3 (75.3-75.3) | 0.0 (0.0-0.0) |  |
| the same, unconstrained: tok/s | 78.3 (78.3-78.3) | 254.3 (254.3-254.3) | 0.31x |
| GSM8K: right | 161 (161-161) | 159 (159-159) | 1.01x |
| start to first reply: s | 1.79 (1.78-1.79) | 1.41 (1.41-1.44) | 1.27x |
| card memory, one chat of 4,096: MiB | 4,183 (4,182-4,186) | 3,947 (3,946-3,947) | 1.06x |

## Qwen3-8B-Q4_K_M

| | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat, short prompt: decode tok/s | 9.2 (9.0-9.4) | 48.9 (46.8-49.1) | 0.19x |
| one chat, short prompt: first token ms | 69.5 (54.7-77.1) | 56.1 (48.6-64.1) | 1.24x |
| one chat, long prompt: decode tok/s | 3.0 (2.9-3.0) | 47.6 (45.7-47.7) | 0.06x |
| one chat, long prompt: first token ms | 649.8 (634.2-672.9) | 478.5 (445.0-542.1) | 1.36x |
| 1 chat at once: tok/s | 38.3 (36.8-38.7) | 43.6 (41.4-48.2) | 0.88x |
| 2 chats at once: tok/s | 70.5 (65.2-70.9) | 86.8 (83.9-91.4) | 0.81x |
| 4 chats at once: tok/s | 142.6 (128.1-145.2) | 162.2 (154.9-164.3) | 0.88x |
| 8 chats at once: tok/s | 242.5 (240.6-250.7) | 262.5 (242.2-288.3) | 0.92x |
| ~32-token prompt: first token ms | 68.9 (53.8-71.9) | 51.9 (47.8-64.0) | 1.33x |
| ~128-token prompt: first token ms | 106.0 (96.7-118.0) | 80.1 (67.3-88.2) | 1.32x |
| ~512-token prompt: first token ms | 413.1 (404.3-435.1) | 250.2 (241.6-270.9) | 1.65x |
| ~1000-token prompt: first token ms | 731.6 (708.7-744.0) | 510.8 (489.2-521.8) | 1.43x |
| ~2000-token prompt: first token ms | 1,347.2 (1,330.6-1,380.4) | 1,014.2 (977.0-1,067.9) | 1.33x |
| ~4000-token prompt: first token ms | 2,735.2 (2,666.7-2,801.9) | 2,064.9 (2,017.6-2,146.5) | 1.32x |
| agent loop, turn 1: first token ms | 938.8 (924.9-1,813.0) | 614.8 (600.9-630.3) | 1.53x |
| agent loop, turn 2: first token ms | 494.2 (475.9-498.0) | 152.6 (149.6-154.4) | 3.24x |
| agent loop, turn 6: first token ms | 565.2 (556.0-577.9) | 165.2 (153.0-171.7) | 3.42x |
| agent loop, all turns: s | 81.28 (79.22-82.78) | 9.61 (9.57-9.69) | 8.45x |
| JSON schema: valid replies | 300 (300-300) | 300 (300-300) | 1.00x |
| JSON schema: tok/s | 107.5 (107.5-107.5) | 142.7 (142.7-142.7) | 0.75x |
| the same, unconstrained: tok/s | 112.7 (112.7-112.7) | 142.2 (142.2-142.2) | 0.79x |
| GSM8K: right | 183 (183-183) | 184 (184-184) | 0.99x |
| start to first reply: s | 4.10 (4.09-25.37) | 2.61 (2.58-2.63) | 1.57x |
| card memory, one chat of 4,096: MiB | 5,814 (5,787-5,843) | 5,249 (5,238-5,282) | 1.11x |

Tests disturbed at every try (heat or other programs): 153 of 294. Failed tests:
- Phi-3.5-mini-instruct-Q4_K_M / agent / mylodon / RuntimeError("{'message': 'generate: launch geometry out of range', 'type': 'invalid_request_error'}")
- Phi-3.5-mini-instruct-Q4_K_M / ttft / mylodon / RuntimeError("{'message': 'generate: launch geometry out of range', 'type': 'invalid_request_error'}")
- gemma-3-4b-it-Q4_K_M / ttft / llama / ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host', None, 10054, None)
