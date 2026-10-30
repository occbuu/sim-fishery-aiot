# Numerical aquaculture control study

Primary article: `../Paper1_FisheryAIoT_V3/Paper_FisheryAIoT_V3.tex`; extended analyses: `../Paper1_FisheryAIoT_V3/supplementary.tex`.

The primary experiments are `sim_02_do_drift_control.py`, `sim_06_control_robustness.py`, and `sim_07_transfer_boundary.py`. The last evaluates 17 gains × 30 paired draws × 3 policies (1,530 rollouts). It is not calibration to a real pond. Run `python run_all_simulations.py --only boundary artifacts` to reproduce the new response map and tables using existing baseline outputs. Run `python -m unittest discover -p "test*.py"` for checks. Network, audit, diagnostics and costs are supplementary modules.

# V3 — Aquaculture Edge-AI Simulation Suite

Bộ code cho bản thảo trong `Paper_FisheryAIoT_V3/`: kiểm toán bằng chứng, điều khiển DO, truyền thông, chi phí, phát hiện bất thường và kiểm tra độ bền của hệ thống. Các kết quả là mô phỏng có seed, không phải số đo triển khai ao hoặc thiết bị thực tế. Gói này chỉ tái tạo bản thảo đó.

## Chạy nhanh

Từ thư mục gốc dự án:

```powershell
python -m pip install -r simulateCode/requirements.txt
python simulateCode/run_all_simulations.py --list
python simulateCode/run_all_simulations.py
```

Hoặc từ thư mục `simulateCode`, chạy `python run_all_simulations.py`. Đường dẫn được xác định từ vị trí script nên không phụ thuộc thư mục terminal. Lệnh mặc định chạy đủ sáu phần theo thứ tự phụ thuộc và cập nhật manifest; lỗi ở một phần sẽ dừng lệnh. Chạy lại sẽ ghi đè các kết quả tương ứng.

Phần điều khiển có nhiều quỹ đạo 30 ngày, bước 5 phút, nên có thể mất hàng chục phút. Các kết quả đã tính sẵn nằm trong `results/` và `figures/`.

## Cấu trúc

| Tệp/thư mục | Vai trò |
| --- | --- |
| `run_all_simulations.py` | Điểm chạy chung, lựa chọn module và manifest |
| `sim_01_literature_audit.py` | Ma trận bằng chứng, kiến trúc, Hình 1–2 |
| `sim_02_do_drift_control.py` | Mô hình DO, biofouling, điều khiển sục khí, Hình 3 |
| `sim_03_network_buffer_fuota.py` | LoRaWAN, ring buffer, FUOTA, Hình 4 |
| `sim_04_tco_sensitivity.py` | Chi phí vòng đời, Monte Carlo, Hình 5 |
| `sim_05_anomaly_cost.py` | Benchmark cảnh báo bất thường và chi phí VND, Hình 6 |
| `sim_06_control_robustness.py` | Giám sát điều khiển, mô hình hai lớp, nhận dạng, điện theo giờ |
| `anomaly.py` | ARX residual, CUSUM, Isolation Forest, luật chẩn đoán và quản lý cảnh báo |
| `config/cost_assumptions.json` | BOM, bảo trì, điện, chiết khấu và các giả định kinh tế |
| `test_simulations.py` | Kiểm thử nhân quả, cảnh báo, điều khiển và chi phí |
| `results/` | Kết quả JSON/CSV và bảng LaTeX |
| `figures/` | Hình PDF/PNG |

## Chạy từng phần

```powershell
python simulateCode/run_all_simulations.py --only audit network
python simulateCode/run_all_simulations.py --only control cost
python simulateCode/run_all_simulations.py --only anomaly robustness
python -m unittest discover -s simulateCode -p test_simulations.py
```

Module được chạy theo thứ tự trong bảng, bất kể thứ tự tham số. `cost` và `anomaly` cần `results/do_drift_control_summary.json` từ `control`; `robustness` cần `results/anomaly_cost_summary.json` từ `anomaly`. Nếu chưa có kết quả phụ thuộc, chạy đủ bộ hoặc chọn thêm module tạo nó. Có thể chạy trực tiếp từng tệp `sim_*.py`.

## Đọc kết quả

- `master_simulation_manifest.json`: chỉ mục kết quả, phần vừa chạy và phạm vi thực thi; chạy từng phần có thể dùng lại kết quả sẵn có của phần khác.
- `literature_readiness_matrix.csv`, `literature_audit_summary.json`: ma trận và tổng hợp bằng chứng.
- `do_drift_control_summary.json/.csv`: điều khiển DO, lịch vệ sinh và sensitivity.
- `network_fuota_summary.json/.csv`: xác suất truyền, lưu đệm và airtime.
- `tco_monte_carlo_summary.json/.csv`: chi phí năm năm và bất định.
- `anomaly_trials.csv`, `anomaly_cost_summary.json`: precision/recall, độ trễ, false alarms, chi phí VND.
- `closed_loop_trials.csv`, `tou_trials.csv`, `control_robustness_summary.json`: thử điều khiển, phân tầng DO, nhận dạng và điện theo giờ.

Module 05–06 xuất bảng/hình vào paper V3 khi thư mục paper có trong cấu trúc dự án. Các hình/bảng đã xuất được giữ trong paper để LaTeX có thể biên dịch độc lập. Các module 01–04 lưu hình trong `figures/`.

## Giả định và giới hạn

Mô hình DO dùng cân bằng khối lượng với bias và trễ cảm biến. Các chính sách trên cùng draw dùng chung thời tiết, nhiễu, WAN và lịch vệ sinh; bộ điều khiển không được đọc latent bias. Control seed `20261019`; anomaly/robustness seed `20261021`. Benchmark anomaly dùng 30 seed đánh giá độc lập, tách khỏi seed phát triển; không bỏ thông tin này khi diễn giải kết quả.

Cảnh báo là giả thuyết chẩn đoán, không xác nhận nguyên nhân hỏng. Báo cáo đồng thời precision, event overlap, notification recall, độ trễ và false-alarm burden. Hai lớp nước và trễ cảm biến là stress tests với giả định xác định; không chứng nhận an toàn ao thực. TCO phụ thuộc giá/tuổi thọ/bảo trì/biểu điện trong cấu hình, không phải báo giá lắp đặt hoặc lợi nhuận đã xác thực.

Nhận dạng hai mức công suất dùng đầu vào lý tưởng 0.5/1.0; `bank_state_for_capacity` minh họa một bank/hai bank đóng ON ở tốc độ cố định. Không có phần mềm tự tạo mức công suất thứ hai từ một contactor; công suất chuyển oxy cộng tuyến tính, bảo vệ và giới hạn khởi động cần kiểm chứng riêng. Đây là mapping thí nghiệm, không phải driver relay thực.

## Cross-block consistency check at transfer ratio 0.70

`python run_all_simulations.py --only blocks artifacts` crosses three frozen forecast fits with the original 50, supervision 30 and map 30 scenario banks (440 rollouts). `sim_08_block_comparison.py` exports exact seeds, coefficients, paired effects and the supplementary 3x3 table. All three historical 0.70 blocks already disable both gain multipliers. The effect differs across scenario banks even with a common forecast; this is not a field-calibrated transfer threshold. `blocks` needs existing baseline outputs for subsequent `artifacts`.

## Vector figures and stress tables

`python run_all_simulations.py --only visuals` regenerates the matched four-policy energy/hypoxia figure, the implemented supervision workflow, the separate identification diagram, trial-0 two-compartment traces and structural/TOU tables. It reuses the saved 30-draw results and explicitly distinguishes trace thresholds from mean hypoxia. Outputs are vector PDF; numerical trace checks are saved in `results/control_visuals_summary.json`.

The primary-paper closed-loop signal diagram and FWI monitor–reference parity/OLS and difference-versus-mean plot are also generated by `build_control_visuals.py`. The optional pair export reuses `DataOpen/analyze_open_boundaries.py`; its default numerical audit remains unchanged. Signed and absolute differences are separate quantities.


## Review-triggered sampling replication (2026-10-28)

`python run_all_simulations.py --only replication` runs `sim_09_replication.py`: three new banks of 100 independent draws, six fixed transfer ratios, hysteresis and gate only (3,600 rollouts). The original map forecast remains frozen. `results/replication_trials.csv` records seeds and paired outcomes; `results/replication_summary.json` records 5,000-resample pointwise bootstrap intervals, Monte Carlo SE and the fraction of worse draws. Bank offsets 12000/13000/14000 are added to 20261028. The same seeds are reused across ratios but not pooled across ratios for inference.

`python ../DataOpen/update_probe_agreement.py` updates the FWI association/agreement statistics from the local pinned snapshot. `build_control_visuals.py` calls the same generator. Correlation and empirical dispersion lines are descriptive, with repeated pond observations; they are not a transfer estimator or validated population agreement limits.

Paper 1 now has three standalone `.tex` files and `references.bib`. From the project root, `python build_manuscript_references.py --paper1` uses IEEEtran/BibTeX to embed bibliographies and regenerate the blind version. Existing table exporters can recreate `tables/*.tex`; manually reconcile regenerated numerical tables with the consolidated manuscript before using a new result set.

No ESP32 or HIL measurement has been performed. The prospective protocol is in the Paper 1 supplementary and `ESP32_VALIDATION_PLAN_VI.md`.
