PYTHON = .venv/bin/python3
PIP = .venv/bin/pip

.PHONY: install predict train visualize clean info precision


install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install numpy matplotlib

predict:
	$(PYTHON) src/predict.py

train:
	$(PYTHON) src/train.py

visualize:
	$(PYTHON) src/visualize.py

precision:
	$(PYTHON) src/precision.py

info:
	@echo "=== ft_linear_regression ==="
	@echo "make install   : Create virtualenv and install dependencies"
	@echo "make train     : Train the linear regression model"
	@echo "make predict   : Predict a car price from its mileage"
	@echo "make visualize : Plot dataset points and regression line"
	@echo "make precision : Calculate model accuracy (R2 & MAE)"
	@echo "make clean     : Remove virtualenv, cache and saved parameters"

clean:
	rm -rf src/__pycache__ theta.txt .venv