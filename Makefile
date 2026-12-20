# SPDX-License-Identifier: Apache-2.0
CC ?= gcc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Werror -fPIC -fstack-protector-strong -D_FORTIFY_SOURCE=2 -pthread

.PHONY: crc32c test lint bench clean

crc32c: fabric/_crc32c.so

fabric/_crc32c.so: fabric/_crc32c.c
	$(CC) $(CFLAGS) -shared -o $@ $<

test: crc32c
	pytest -v

lint:
	ruff check fabric tests scripts

bench: crc32c
	python3 -m fabric.bench

clean:
	rm -f fabric/_crc32c.so fabric/*.o
