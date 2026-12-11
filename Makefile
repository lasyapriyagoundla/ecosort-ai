.PHONY: demo gpu test lint loadtest smoke convert down

demo:        ## full stack, demo mode (no GPU)
	docker compose up --build

gpu:         ## full stack with the real model on an NVIDIA GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

test:
	pytest -q

lint:
	ruff check backend ml scripts

smoke:       ## against a running stack
	python scripts/smoke_test.py --base http://localhost:8000

loadtest:    ## against a running stack, 50 users for 3 minutes
	locust -f loadtest/locustfile.py --headless --host http://localhost:8000 -u 50 -r 5 -t 3m \
	  --csv loadtest/results/run --html loadtest/results/report.html
	python loadtest/check_slo.py loadtest/results/run_stats.csv

convert:     ## make convert CKPT=/path/to/mask2former_swinl_fold_0_best.pt
	python ml/convert_checkpoint.py --ckpt $(CKPT) --out checkpoints/fold_0

down:
	docker compose down
