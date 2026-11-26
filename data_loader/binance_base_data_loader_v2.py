"""
Giữ tương thích ngược cho mọi XML cũ đang trỏ vào `binance_base_data_loader_v2.py`:
Ủy thác trực tiếp sang `binance_base_data_loader_v3.py` cùng thư mục.
"""
import importlib.util
import os

_v3_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "binance_base_data_loader_v3.py")
_spec = importlib.util.spec_from_file_location("binance_base_data_loader_v3", _v3_path)
_v3_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v3_mod)

build_data = _v3_mod.build_data
test_data = _v3_mod.test_data

__all__ = ["build_data", "test_data"]
