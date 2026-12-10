IEEE Access Rev1 — 10/12/2026

Mục đích: đáp ứng 24 nhận xét trong EmailComments.docx, giữ nguyên dữ liệu
submitted gốc. Code, firmware, log và kết quả sửa bài đã gộp vào simulateCode.

CHẠY PHẦN SỐ
Python có numpy, pandas, scipy, matplotlib (đã chạy trên Python 3.14).
  python simulateCode/run_revision.py
  python simulateCode/match_runtime.py
  python simulateCode/extended_power.py
  python simulateCode/render_figures.py
  python -m unittest discover -s simulateCode -p "test_*.py"

run_revision.py giữ seed forecast baseline 20261026, map/replication 20261019,
supervision 20261021. Ba bank 100 draws ở ratio .70 được chạy lại đúng seed.
Không tune threshold/forecast theo kết quả sửa bài. File results được tạo mới
trong results/ cùng kết quả submitted; không ghi đè tệp gốc. Riêng TOU sửa bài
được lưu là results/revision_tou_trials.csv, còn results/tou_trials.csv là bản gốc.

Hysteresis cùng reading history được replay từ y của gate; không nhầm với
hysteresis trên một ao số tiến hóa riêng. Matched-rate dùng oracle transfer
chỉ để attribution. Zero-bias vẫn giữ lag/noise/weather/demand.

match_runtime.py là đối chứng hồi cứu: chọn chỉ theo tổng runtime, không xem
hypoxia; kết quả hiện tại dùng cùng 67 clock slots cho tất cả 30 draws. Lịch
calibration trên bank độc lập được giữ riêng, kể cả sai khác runtime 2,6%.

Refinement dùng plant_substeps và sensor_substeps, giữ sampling/control/noise
5 phút. Process increment của mỗi khoảng được chia qua substeps; không tạo
nhiễu mới ở cadence khác. Không suy ra hội tụ của mô hình noise liên tục.

HARDWARE ĐÃ THỰC HIỆN
ESP8266EX, MAC c8:c9:a3:2d:61:9f, COM7, 4 MiB flash.
ESP32-S3 rev0.2, MAC 7c:e8:b1:a3:f3:64, COM5, 16 MiB flash.
Cả hai đã sao lưu toàn flash hiện tại trước erase; backup_manifest.json lưu
SHA-256 và kích thước. erase_flash chạy thành công, đọc kiểm tra 64 KiB đầu
và cuối đều 0xFF, sau đó nạp firmware và esptool xác minh hash đã ghi.
Firmware Rev1 còn cài trên hai board. Không nối relay/motor hay bật output GPIO.

Nguồn: hardware/firmware/src/main.cpp; cấu hình: platformio.ini.
Forecast ridge 7 coefficients và estimator/smoothing chạy trên MCU. Host
AUTO gửi seq,y,hour,saturation,cleaning,mode; không gửi forecast/bias/true K.
Các packet STEP cũ chỉ dùng để conformance/fault test riêng biệt.
AUTO mode 0 là gate, mode 1 là veto; RESET xóa trạng thái và disarm timeout.

Build với PlatformIO 6.2.0 và package versions pin trong platformio.ini.
Trên Windows phải dùng đường dẫn ngắn để GCC S3 không vượt command-line limit:
  subst W: C:\OccBuu\Paper2026\10_AIoT_Fishery_Review
  $env:PLATFORMIO_CORE_DIR='W:/.tooling/platformio-core'
  .tooling/platformio-venv/Scripts/python.exe -m platformio run -d W:/simulateCode/hardware/firmware -e esp8266_4m
  .tooling/platformio-venv/Scripts/python.exe -m platformio run -d W:/simulateCode/hardware/firmware -e esp32s3_16m
  subst W: /d
Chỉ map khi W chưa dùng; luôn bỏ alias sau build. BIN/ELF cuối cùng giữ trong
hardware/firmware/artifacts; logs lưu các build cuối cùng thành công, không tính
các lỗi truy cập sandbox ban đầu là phép đo trên board.

flash_revision.py kiểm tra đúng MAC, backup size và S3 security flags trước
erase/flash. Script này THỰC SỰ XÓA flash; chỉ chạy lại khi cần cài lại firmware.
Không thay efuse, secure boot hay encryption. Backup là dữ liệu phục hồi riêng,
không đưa lên archive nghiên cứu. Bản trước đó vẫn ở Code/HardwareTests_20261030.

Test hardware với Python scientific và pyserial (ở venv hiện hữu):
  $env:PYTHONPATH=(Resolve-Path .tooling/platformio-venv/Lib/site-packages).Path
  python simulateCode/hardware/test_onboard.py --port COM7 --board esp8266
  python simulateCode/hardware/test_onboard.py --port COM5 --board esp32s3
Test này áp dụng lệnh board trả về cho khoảng plant kế tiếp; 4 run/board,
863 command/run, 3452 command/board. Seed scenario 20262210, ratios .7/1.0,
gate/veto. Đây là 72h trên đồng hồ mô phỏng accelerated, không phải 72h soak.

  .tooling/platformio-venv/Scripts/python.exe simulateCode/hardware/host/collect_serial.py --port COM7 --label Rev1_ESP8266
  .tooling/platformio-venv/Scripts/python.exe simulateCode/hardware/host/collect_serial.py --port COM5 --label Rev1_ESP32S3
Mỗi board: 1016 fixtures, 3048 kernel outputs, bốn fault checks, 20 bench blocks.
Faults này kiểm tra STEP/framing, không thay thế test recovery AUTO dài hạn.

Log serial byte-level gồm UTC, monotonic timestamp, TX/RX hex. MCU timer bao
trùm predictor/estimator/decision sau parsing, trước format/transmit. RTT host
đo riêng; heap là observed minimum, không phải peak SRAM/stack. Không đo
PSRAM, sensor response, relay feedback, motor startup, current hay real power.

KHÔI PHỤC FLASH TRƯỚC REV1 (nếu tác giả muốn sau này)
Xác nhận lại MAC và kích thước/hash trước khi ghi bản backup tương ứng:
  esptool.py --chip esp8266 --port COM7 --baud 921600 write_flash --flash_mode keep --flash_freq keep --flash_size keep 0 hardware/backups/esp8266_before_rev1.bin
  esptool.py --chip esp32s3 --port COM5 --baud 2000000 write_flash --flash_mode keep --flash_freq keep --flash_size keep 0 hardware/backups/esp32s3_before_rev1.bin
Không khôi phục tự động sau test vì người dùng yêu cầu cài code mới.

Không push GitHub hoặc resubmit tự động. Nguồn và results local đã sẵn sàng
đóng gói; bản backup flash không nằm trong gói supplementary công khai.

ĐỐI CHIẾU ĐƯỜNG DẪN CŨ
Các đường dẫn simulateCode/rev1 trong log và bản thảo lịch sử tương ứng trực tiếp
với simulateCode hiện tại; xem MIGRATION_PATHS.json. Ngoại lệ là TOU sửa bài:
results/tou_trials.csv cũ của Rev1 -> results/revision_tou_trials.csv hiện tại.
