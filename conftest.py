# File này để trống có chủ đích. Khi có conftest.py ở thư mục gốc, pytest tự thêm thư mục gốc
# vào sys.path, nhờ đó các test (và code) dùng được `from src.common... import ...`.
# Chạy test từ thư mục gốc repo:  python -m pytest -q
