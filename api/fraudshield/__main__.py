from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time

from fraudshield.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraudshield")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="HTTP API")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("worker", help="Redis Streams consumer")
    sub.add_parser("migrate", help="apply SQL migrations")
    train = sub.add_parser("train", help="generate data, train, write the model + model card")
    train.add_argument("--out", default=None)
    bench = sub.add_parser("bench", help="latency benchmark of the scoring path")
    bench.add_argument("--n", type=int, default=3000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()

    if args.cmd == "train":
        from fraudshield import training_job

        return training_job.main([args.out] if args.out else [str(settings.model_path)])
    if args.cmd == "migrate":
        from fraudshield.infrastructure.migrate import migrate

        print("applied:", migrate(settings.database_url) or "nothing to do")
        return 0
    if args.cmd == "bench":
        from fraudshield import benchmark

        return benchmark.main(settings, args.n)

    from fraudshield.composition import build
    from fraudshield.infrastructure.migrate import migrate

    migrate(settings.database_url)
    container = build(settings)
    if args.cmd == "serve":
        import uvicorn

        from fraudshield.interface.api import create_app

        uvicorn.run(create_app(container), host="0.0.0.0", port=args.port, log_level="info")
        return 0
    worker = container.worker(f"{socket.gethostname()}-{os.getpid()}")
    logging.getLogger("fraudshield").info("worker started")
    while True:
        try:
            worker.run_once(block_ms=1000)
        except Exception:
            logging.getLogger("fraudshield").exception("worker loop error; retrying")
            time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())
