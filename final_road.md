# FINAL ROADMAP — AI Cloud / Platform / DevOps / MLOps / AIOps / LLMOps Engineer

> One consolidated, interview-oriented roadmap merging the Python, Golang, and AI-Cloud-Infrastructure roadmaps.
> Target roles: **Cloud DevOps Engineer, Platform Engineer, DevOps Engineer, MLOps Engineer, AIOps Engineer, LLMOps Engineer.**
> Goal: be **job-ready and interview-ready** — not a full backend engineer, but able to do *everything these roles require*.
>
> This file does **not** explain concepts. It is a **complete checklist of every topic and sub-topic** you must be able to talk about and do. Use it as: (1) a study syllabus, (2) a pre-interview audit checklist, (3) a spaced-repetition tracker.

---

## 0. HOW TO USE THIS ROADMAP

### 0.1 The two layers
This roadmap has two layers, use both:
- **Layer 1 — The 21-Day Sprint (Section 1).** A prioritized, day-by-day critical path to get *interview-conversant* fast. This is what you do in your 2–3 week window.
- **Layer 2 — The Topic Catalog (Sections 3–15).** The exhaustive "miss nothing" sub-topic lists. The sprint points into these. After the interview crunch, you keep returning here to convert "conversant" into "mastered."

### 0.2 The honest expectation setting
- 2–3 weeks **cannot** make you master all three original roadmaps. It **can** make you: (a) confidently pass screening + most technical rounds for the DevOps/Platform/MLOps band, (b) go *deep* on 3–4 areas that are genuinely yours, (c) *intelligently discuss* everything else.
- The 2026 interview reality (validated from current sources): interviews go **a mile wide** — "know a little about a lot, go deep where your experience is real." Live-troubleshooting rounds ("SSH into a container that won't start, narrate your thinking") and system design now matter **more than tool trivia**.
- So: prioritize **doing** (labs, capstones, narrating out loud) over passive reading.

### 0.3 The "learn once, never forget" engine (non-negotiable)
Memory is built by **active recall + spaced repetition + interleaving + teaching**, never by re-reading. Apply this every single day:

1. **Active recall, not review.** After studying a sub-topic, close the file and write/say the answer from memory. Struggling to recall *is* the learning. Re-reading feels productive and isn't.
2. **Spaced repetition schedule (the retention spine).** Every topic you "learn" gets reviewed on this curve. Track it in Section 16's table.
   - Review 1: **same day**, ~6–8 hrs later (or end of day).
   - Review 2: **Day +1**.
   - Review 3: **Day +3**.
   - Review 4: **Day +7**.
   - Review 5: **Day +16**.
   - Review 6: **Day +35**, then monthly.
   - A "review" = active recall (blurt everything you know), then check gaps against the catalog. 5–10 min per topic, not a re-read.
3. **Interleaving.** Never study one domain for 8 hours. Mix: e.g., Kubernetes + a Python script + 2 DSA problems + 1 system-design prompt in the same day. Interleaving feels harder, retains far better.
4. **Feynman / teach-back.** Once per day, explain one topic out loud as if to a junior — on a whiteboard or to a rubber duck. If you stumble, that's your next review target. **Record yourself** for the system-design and behavioral answers.
5. **Build it, break it, fix it.** For every infra topic, do the lab. Then *deliberately break it* (kill a pod, corrupt state, misconfigure ingress) and debug. Broken-and-fixed memories are the ones that survive interview pressure.
6. **One flashcard per sub-topic.** Use Anki (or paper). Front = question ("What are the 4 k8s Service types and when each?"), back = answer. Cards are made *from your own recall failures*, not copied wholesale.
7. **Cornell-style notes.** Keep a single notes file per module: left column = cue questions, right = notes, bottom = 3-line summary. Review by covering the right column and answering the cues.

### 0.4 Daily structure (every study day)
- **Warm-up (20 min):** spaced-repetition reviews due today (active recall) + 1 flashcard pass.
- **DSA (45–60 min):** 2 problems on the day's pattern (Section 6). Always narrate complexity.
- **Primary deep block (2.5–3 hrs):** the day's main module + its **lab**.
- **Secondary interleave block (1–1.5 hrs):** a *different* domain (e.g., Python/Go scripting, or a system-design prompt).
- **Teach-back + journal (20 min):** explain one thing out loud; log what to re-review.
- **Mock pressure (2–3×/week):** one timed system-design or behavioral answer, recorded.

### 0.5 Legend used throughout
- 🔴 **Must-know** for the sprint / will very likely be asked.
- 🟡 **Should-know** — go deep if it's "your" area or time allows.
- 🟢 **Nice-to-have / senior signal** — discuss intelligently, deep-dive post-offer.
- 🧪 = hands-on lab. 🎯 = interview question cluster. 🧩 = DSA. 🏗️ = capstone tie-in.

---

## 1. THE 21-DAY SPRINT (LAYER 1 — PRIORITIZED CRITICAL PATH)

> Assumes ~6–8 focused hours/day. If you have only 14 days, do the **🔴 lines only** and compress Weeks: drop Go to "read-only," halve DSA. If you have prior DevOps experience, skip what you already own and spend the time on labs + mocks.
>
> Each day = **Recall warm-up → DSA → Primary module (+lab) → Interleave → Teach-back.** Module numbers (M#) point into the Layer-2 catalog.
>
> ⚠️ **Do Phase 0 FIRST.** DSA problems and the labs assume you can already write basic Python/Go (variables, loops, functions, lists/dicts) and reason about **time/space complexity**. If you're new to programming, do **not** start Day 1's DSA until Phase 0 is done — you'd be doing array problems with no language to write them in. If you already code, skim Phase 0 in a day and move on.

### PHASE 0 — PROGRAMMING PRIMER (do before Week 1) 🔴 — *the foundation DSA & labs stand on*
> Goal: write small programs in **Python** (primary) and read/write basic **Go**, and understand **Big-O**. Beginners: budget 3 days; if you have <3 weeks total, overlap this with Day 1–2 evenings. This is the "practice a little Python & Go basics first" layer.
- **Day 0.1 — Python absolute basics (M5-Py Tier 0/1).** 🔴 Install + REPL + run a `.py`; `print()`/`input()`; **variables & assignment**, comments, indentation; **data types** (int/float/str/bool/None); **operators** (arithmetic, comparison, logical, membership `in`); **strings** (f-strings, slicing, methods); **conditionals** (if/elif/else); **loops** (`for`, `while`, `range`, `enumerate`, `break`/`continue`); **collections** (list, dict, set, tuple — create/index/iterate/common methods); **functions** (def, args, return). 🧪 FizzBuzz; reverse a string; word-frequency count with a dict; sum/max of a list by hand. 🧩 *No LeetCode yet — just fluency drills.*
- **Day 0.2 — Time & Space Complexity (M6.1) + Python data-structure costs.** 🔴 **Big-O / Θ / Ω**, why we care, common classes (O(1), O(log n), O(n), O(n log n), O(n²), O(2ⁿ)); how to read complexity from loops/nesting; **space complexity**; the cost of list vs dict vs set operations (lookup/insert/append); how to estimate feasibility from input size. 🧪 Annotate the Big-O of your Day-0.1 snippets; rewrite an O(n²) duplicate-check as O(n) with a set. 🎯 "What's the complexity of this loop? How would you make it faster?"
- **Day 0.3 — Go absolute basics (M5-Go Tier 1) + first concurrency taste.** 🔴 `go run`/modules; `package main`, `func main`, `fmt.Println`; **variables** (`var`, `:=`, `const`, `iota`), zero values; **types**, **operators**; **for loop** (Go's only loop) + `range`; `if`/`switch`; **functions** (multiple returns, `defer`); **slices & maps** (basics), **structs**; **error handling** (the `if err != nil` idiom); a first **goroutine + channel + WaitGroup** ("hello from a goroutine"). 🧪 Port FizzBuzz + word-count to Go; spawn 3 goroutines that print concurrently. 🎯 "Why does Go have only `for`? value vs pointer? what's a goroutine?"
- **Bridge:** after Phase 0 you can write loops/functions/collections in both languages and state complexity — *now* the Day-1+ DSA (Arrays/Hashing onward) and the Python/Go labs make sense.

### WEEK 1 — Foundations + Core Cloud-Native (be dangerous fast)
- **Day 1 — Linux + Bash (M1, M4).** 🔴 Processes, signals, fs, permissions, systemd, journald, networking commands. 🧪 Write 3 bash scripts (log rotation, healthcheck loop, backup-to-S3 stub). DSA: **Arrays/Hashing (2)** — *builds directly on Phase 0; state complexity for each*. 🎯 "A process is eating CPU — walk me through diagnosis."
- **Day 2 — Networking (M2).** 🔴 OSI/TCP-IP, TCP handshake, DNS resolution path, HTTP/HTTPS, TLS handshake, load balancing L4 vs L7, CIDR/subnetting, NAT. 🧪 `dig`/`curl -v`/`tcpdump`/`ss` drills. DSA: Two Pointers (2). 🎯 "What happens when you type a URL and hit enter" (full path).
- **Day 3 — Git + Docker (M3, M10).** 🔴 Git internals, rebase vs merge, branching strategy; Docker images/layers/multistage, networking, volumes, Dockerfile best practices, distroless. 🧪 Multi-stage Dockerfile for a Python + a Go app, < 50MB. DSA: Sliding Window (2). 🎯 "Reduce a 1.2GB image to 80MB."
- **Day 4 — Kubernetes core I (M11).** 🔴 Architecture (api-server, etcd, scheduler, controller-manager, kubelet, kube-proxy), Pods, ReplicaSets, Deployments, Services (ClusterIP/NodePort/LoadBalancer/ExternalName/Headless), Endpoints/EndpointSlices. 🧪 `kind`/`minikube`: deploy app, expose via each Service type. DSA: Stack (2). 🎯 "ClusterIP vs NodePort vs LoadBalancer vs Ingress."
- **Day 5 — Kubernetes core II (M11).** 🔴 ConfigMaps/Secrets, probes (liveness/readiness/startup), resource requests/limits, QoS classes, namespaces, labels/selectors, Ingress + Ingress controller, HPA. 🧪 Add probes, HPA, ingress to Day-4 app; break readiness and observe. DSA: Queue/Heap (2). 🎯 "Pod is CrashLoopBackOff — debug live."
- **Day 6 — Terraform (M12).** 🔴 Providers, resources, state, remote backend (S3+DynamoDB lock), modules, variables/outputs, plan/apply, drift, import, workspaces. 🧪 Provision a VPC + EKS-lite (or LocalStack) with reusable module. DSA: Linked List (2). 🎯 "How do you manage state in a team / prevent drift?"
- **Day 7 — REVIEW + AWS core (M9) + Mock #1.** 🔴 IAM (users/roles/policies/STS/assume-role), VPC (subnets, RT, IGW, NAT GW, SG vs NACL), EC2, S3, EKS, ECR, CloudWatch. Spaced-recall ALL week-1 topics (blurt sheets). 🧪 — . **Mock: 45-min system design "design a scalable web app on AWS."** 🎯 SG vs NACL; IAM role vs policy.

### WEEK 2 — Programming + CI/CD + Observability + Security (be useful)
- **Day 8 — Python for platform I (M5-Py).** 🔴 *(builds on Phase 0 basics)* Idioms, data structures, comprehensions, functions, error handling, modules, venv/poetry/uv, typing, logging, subprocess, pathlib, argparse/click. 🧪 CLI tool that audits k8s resources via the Python client. DSA: Hashing review (2). 
- **Day 9 — Python for platform II (M5-Py).** 🔴 boto3, requests, FastAPI basics, pydantic, pytest, async basics, Docker SDK, k8s client. 🟡 decorators, context managers, generators, GIL. 🧪 FastAPI healthcheck + metrics endpoint, dockerized. DSA: Trees (2). 🎯 "GIL — what is it, when does it bite, how to work around."
- **Day 10 — Go for infra (M5-Go).** 🔴 *(builds on Phase 0 Go basics)* Deepen: structs/methods, interfaces, error wrapping, **goroutines, channels, select, context**, sync primitives, modules. 🟡 build a CLI (cobra). 🟢 client-go basics. 🧪 Concurrent port-scanner / healthchecker with worker pool + context cancel. DSA: Trees/BFS-DFS (2). 🎯 "Goroutine vs thread; channel vs mutex."
- **Day 11 — CI/CD (M13) + GitOps (M14).** 🔴 Pipeline stages, GitHub Actions (workflows, jobs, matrix, secrets, OIDC), build→test→scan→push→deploy, artifact mgmt; GitOps model, ArgoCD (Application, sync, drift, rollback), Helm (charts, values, templating), Kustomize. 🧪 Actions pipeline: build image → trivy scan → push ECR → ArgoCD deploy. DSA: Graphs (2). 🎯 "Design a monorepo pipeline avoiding full rebuilds."
- **Day 12 — Observability (M15).** 🔴 Three pillars; Prometheus (metrics types, PromQL, exporters, scraping, Alertmanager), Grafana, logs (Loki/ELK), tracing (OpenTelemetry, Jaeger), RED/USE methods, SLI/SLO/SLA, error budgets. 🧪 Instrument Day-9 app with Prometheus client + Grafana dashboard + an alert. DSA: Graphs (2). 🎯 "What do you alert on; symptom vs cause alerting."
- **Day 13 — Security / DevSecOps (M16).** 🔴 Secrets mgmt (Vault, External Secrets, sealed secrets, KMS), image scanning (Trivy/Grype), SBOM, supply chain (cosign/SLSA), k8s security (RBAC, PSA, network policies, seccomp), IAM least-privilege, TLS/mTLS, OWASP basics, OAuth2/OIDC/JWT. 🧪 Add RBAC + NetworkPolicy + signed images to your cluster. DSA: Backtracking (2). 🎯 "Secret leaked in git — incident response."
- **Day 14 — REVIEW + Databases (M17) + Mock #2.** 🔴 SQL vs NoSQL, indexing, transactions/ACID, replication, sharding, Redis/caching patterns, connection pooling; **vector DBs (embeddings, ANN, Pinecone/pgvector/Weaviate/Milvus)**. Spaced-recall all week-2. **Mock: live-troubleshooting + behavioral STAR ×2.** 🎯 "When NoSQL over SQL; cache invalidation strategies."

### WEEK 3 — AI/ML platform + System Design + Interview polish (be hireable for THIS band)
- **Day 15 — ML & MLOps fundamentals (M19, M20).** 🔴 ML lifecycle, train/serve split, feature stores, experiment tracking (MLflow/W&B), model registry, data/model versioning (DVC), pipelines (Kubeflow/Airflow/Argo Workflows), CI/CD for models, drift/monitoring. 🧪 MLflow track + register a toy model; serve it. 🎯 "MLOps vs DevOps differences."
- **Day 16 — Model serving + GPU infra (M20, M24).** 🔴 Serving (KServe, Triton, TorchServe, vLLM, TGI), batching/dynamic batching, autoscaling to zero (KEDA), canary for models; GPU scheduling in k8s (device plugin, MIG, time-slicing, node selectors/taints), CUDA basics, cost. 🧪 Deploy a model on KServe or vLLM locally. 🎯 "How to autoscale GPU inference cost-effectively."
- **Day 17 — LLMOps + RAG (M21).** 🔴 LLM serving, tokenization, context window, KV cache, prompt mgmt/versioning, evaluation (LLM-as-judge, Ragas), guardrails, caching, observability (Langfuse/Phoenix); **RAG: chunking, embeddings, vector store, retrieval, re-ranking, hybrid search**. 🧪 Build a small RAG over your own notes (pgvector + an LLM). 🎯 "MLOps vs LLMOps; how you'd eval a RAG system."
- **Day 18 — Agentic AI + Fine-tuning (M22, M23).** 🔴 Agent loop (reason/act/observe), tool calling, **frameworks: LangChain, LangGraph, CrewAI, AutoGen, ADK**, MCP, memory, multi-agent orchestration, human-in-the-loop; **fine-tuning: full vs PEFT, LoRA, QLoRA, adapters, prefix/prompt tuning, DPO/RLHF**; **optimization: quantization (GPTQ/AWQ/GGUF/bitsandbytes), pruning, distillation**. 🧪 Build a 2-tool LangGraph agent; (optional) LoRA fine-tune a small model on Colab. 🎯 "Explain LoRA vs QLoRA; when fine-tune vs RAG vs prompt."
- **Day 19 — System Design (M26).** 🔴 Framework (requirements→estimates→API→data→HLD→deep-dive→bottlenecks→tradeoffs), building blocks (LB, cache, queue, CDN, DB scaling, consistency, CAP), **infra/platform design** (multi-region k8s, CI/CD platform, observability platform), **ML system design** (recommendation, RAG service, training platform, feature store). 🧪 2 full designs on whiteboard, recorded. 🎯 design rubric drills.
- **Day 20 — Capstone polish + AIOps (M25) + resume/projects (M28).** 🔴 Pull your week's labs into 1–2 coherent capstones you can demo and narrate end-to-end (M28). AIOps: anomaly detection, alert correlation, automated remediation, log analytics. Prep STAR stories mapped to each JD bullet. 🧪 Record a 5-min demo of your capstone. 
- **Day 21 — FULL MOCK DAY + spaced-recall everything.** Mock loop: 1 coding (DSA), 1 system design, 1 live-troubleshooting, 1 behavioral, 1 deep-dive in your strongest area. Blurt-sheet every module header from memory; anything you can't recall → schedule into the Section 16 tracker. Build the **pre-interview cheat-sheet** (Section 16.3).

### After Day 21 (retention loop)
- Keep the **spaced-repetition tracker (Section 16)** running. Each interview, re-skim the relevant module's sub-topic list as a checklist the night before. Convert weak 🟡/🟢 items to 🔴 mastery one module per week.

---

## 2. JD → MODULE COVERAGE MAP (sanity check: nothing missed)

> Mapping a representative Cloud-DevOps/AI JD to this roadmap so you can see every requirement is covered. Your real JD will vary — re-map it before each interview.

| JD requirement (example) | Where covered |
|---|---|
| Kubernetes, Docker, AWS, OpenShift | M9 (AWS), M10 (Docker), M11 (K8s), M11.X (OpenShift notes) |
| Strong Python | M5-Py |
| AI/ML frameworks (PyTorch, TensorFlow, Hugging Face) | M19, M20, M23 |
| Agent Development Kits / agentic frameworks (LangChain, AutoGPT, CrewAI) | M22 |
| Training & fine-tuning language models | M23 |
| IaC scripting (Terraform / CloudFormation) | M12 |
| AWS APIs, CLI, SDKs | M9, M5-Py (boto3) |
| AWS ML/GenAI (SageMaker, Bedrock, AI services) | M9 (AWS AI/ML block), M20, M21 |
| GCP / Azure + their ML platforms (Vertex AI, Azure ML/OpenAI) | M9b |
| Config management / golden images (Ansible, Packer) | M12b |
| GitOps, Helm charts, ArgoCD, progressive delivery | M14 |
| Service mesh (Istio/Linkerd) | M14b |
| Build a REST/gRPC API | M5-Build (A) |
| Build a K8s operator/controller | M5-Build (B), M11 |
| CI/CD | M13, M14 |
| PEFT (LoRA, QLoRA, Adapters, Prefix tuning) | M23 |
| Quantization, pruning, optimization | M23 |
| Vector DBs, embeddings, retrieval | M17.4, M21 |
| Bash + Linux | M1, M4 |
| Risk/controls, change, system design, comms | M16, M26, M27 |
| DSA / coding round | M6 |

---

# LAYER 2 — THE TOPIC CATALOG (MISS NOTHING)

## 3. FOUNDATIONS

### M1 — Linux & Operating Systems 🔴
- **Boot & init:** BIOS/UEFI, GRUB, kernel load, initramfs, init → systemd, runlevels/targets.
- **Process management:** process vs thread, PID/PPID, fork/exec/wait, process states (R/S/D/Z/T), zombie & orphan processes, `ps`, `top`/`htop`, `pgrep`/`pkill`, nice/renice, priorities, foreground/background, jobs, `nohup`, `&`, disown.
- **Signals:** SIGTERM/SIGKILL/SIGINT/SIGHUP/SIGSTOP/SIGCONT/SIGCHLD, trap handling, kill semantics, why SIGKILL can't be caught, graceful shutdown.
- **Memory:** virtual vs physical, paging, swap, OOM killer + oom_score, `free`, `vmstat`, page cache, buffers, shared memory, `/proc/meminfo`.
- **CPU & scheduling:** load average (1/5/15), CFS scheduler, context switches, run queue, `mpstat`, `uptime`, steal time (cloud).
- **Filesystem:** inodes, hard vs symbolic links, mount/umount, `/etc/fstab`, ext4/xfs/btrfs, FHS layout (`/etc /var /proc /sys /dev /tmp /opt`), disk usage `df`/`du`, `lsof`, file descriptors, ulimit, fsck, journaling.
- **Permissions:** rwx, octal, ownership, chown/chmod/chgrp, umask, setuid/setgid/sticky bit, ACLs (getfacl/setfacl), capabilities (getcap/setcap).
- **Users & auth:** /etc/passwd, /etc/shadow, /etc/group, sudo/sudoers, PAM basics, su vs sudo, SSH key auth, ssh-agent, authorized_keys, known_hosts.
- **systemd:** units (service, socket, timer, target, mount), `systemctl` (start/stop/enable/status/daemon-reload), unit file anatomy (`[Unit][Service][Install]`), Restart policies, `journalctl` (filtering, `-u`, `-f`, `--since`, priorities), timers vs cron.
- **Networking (host):** `ip a`/`ip r`, `ss`/`netstat`, `/etc/hosts`, `/etc/resolv.conf`, NIC config, routing table, `ping`/`traceroute`/`mtr`, `nc`, `dig`/`nslookup`, iptables/nftables basics, firewalld/ufw.
- **Package mgmt:** apt/dpkg, yum/dnf/rpm, repos, pinning, snap/flatpak (awareness).
- **cgroups & namespaces (container foundations):** namespaces (pid, net, mnt, uts, ipc, user, cgroup), cgroups v1 vs v2, controllers (cpu, memory, io, pids), how Docker/k8s use them.
- **Performance & debugging:** `strace`, `ltrace`, `perf`, `dmesg`, `/proc` & `/sys`, `sar`, `iostat`, `iotop`, `tcpdump`, identifying CPU vs memory vs IO vs network bound.
- **Disk/IO:** LVM (PV/VG/LV), RAID levels, mount options, block vs file vs object storage.
- 🧪 Labs: diagnose a runaway process; fill a disk and recover; write a systemd service + timer; trace syscalls of a binary; tune ulimits.
- 🎯 Z process; SIGTERM vs SIGKILL; what load avg 8 on 4-core means; OOM kill investigation; inode exhaustion with free disk space.

### M2 — Networking 🔴
- **Models:** OSI 7 layers, TCP/IP 4 layers, encapsulation, what lives at each layer.
- **Ethernet/L2:** MAC, ARP, switching, VLANs, MTU, jumbo frames.
- **IP/L3:** IPv4 vs IPv6, CIDR notation, subnetting & supernetting, private ranges (RFC1918), public vs private IP, /8 /16 /24 math, broadcast/network address.
- **TCP:** 3-way handshake (SYN/SYN-ACK/ACK), 4-way close (FIN), sequence/ack numbers, sliding window, flow control, congestion control (slow start, AIMD), retransmission, TIME_WAIT/CLOSE_WAIT states, keepalive, Nagle, head-of-line blocking.
- **UDP:** connectionless, datagram, use cases (DNS, QUIC, streaming, VoIP), vs TCP tradeoffs.
- **DNS:** record types (A, AAAA, CNAME, MX, TXT, NS, SOA, SRV, PTR), recursive vs iterative resolution, root→TLD→authoritative path, TTL & caching, resolvers, `dig` trace, split-horizon, DNS-based load balancing, DNS in k8s (CoreDNS, ndots).
- **HTTP/HTTPS:** methods, status codes (1xx–5xx), headers, cookies, sessions, keep-alive, HTTP/1.1 vs HTTP/2 (multiplexing) vs HTTP/3 (QUIC), idempotency, caching headers, CORS, REST semantics.
- **TLS/SSL:** handshake (ClientHello/ServerHello, cipher negotiation, key exchange), symmetric vs asymmetric, certificates, CA chain, X.509, SNI, mTLS, TLS 1.2 vs 1.3, perfect forward secrecy, cert rotation, Let's Encrypt/ACME.
- **Load balancing:** L4 vs L7, algorithms (round robin, least conn, weighted, IP hash, EWMA), health checks, sticky sessions, connection draining, global vs regional LB, DNS LB, Anycast.
- **Cloud/virtual networking:** VPC, subnets (public/private), route tables, internet gateway, NAT gateway/instance, peering, transit gateway, VPC endpoints (gateway/interface), security groups (stateful) vs NACLs (stateless), flow logs.
- **NAT:** SNAT/DNAT, PAT, port forwarding, hairpin NAT, NAT in k8s.
- **Proxies:** forward vs reverse proxy, API gateway, WAF, CDN (edge caching, origin, cache invalidation, TTL).
- **VPN:** site-to-site, client VPN, IPSec, WireGuard basics.
- **Service mesh networking:** sidecar (Envoy), mTLS, L7 routing, retries/timeouts/circuit breaking at mesh layer (cross-ref M11).
- **Tools:** `dig`, `curl -v`, `tcpdump`/`wireshark`, `ss`, `nmap`, `traceroute`/`mtr`, `iperf`, `openssl s_client`.
- 🧪 Labs: capture & read a TCP handshake in tcpdump; inspect a TLS handshake with openssl; trace DNS resolution; subnet a VPC on paper.
- 🎯 URL-to-render full path; TCP vs UDP; TIME_WAIT vs CLOSE_WAIT; SG vs NACL; how HTTPS keeps you safe; what is a CNAME vs A.

### M3 — Git & Version Control 🔴
- Internals: objects (blob, tree, commit, tag), SHA, refs, HEAD, the index/staging area, `.git` layout, packfiles.
- Core flow: clone, add, commit, push, pull, fetch, status, diff, log, show.
- Branching: create/switch, merge (fast-forward vs 3-way), rebase (interactive, squash, fixup), cherry-pick, `reflog`, detached HEAD.
- Conflict resolution; merge vs rebase tradeoffs; `git bisect`.
- Undo: reset (soft/mixed/hard), revert, restore, checkout, `clean`, amend, stash.
- Remotes: origin/upstream, tracking branches, tags (lightweight vs annotated), `git remote`.
- Workflows: trunk-based, GitFlow, GitHub Flow, feature branches, fork-and-PR; semantic versioning; conventional commits.
- Collaboration: PRs, code review, protected branches, CODEOWNERS, signed commits (GPG/SSH), hooks (pre-commit), submodules (awareness), monorepo vs polyrepo, LFS.
- 🎯 merge vs rebase; recover a deleted branch; undo a pushed commit; what's in a commit object.

### M4 — Shell & Bash Scripting 🔴
- Shell basics: variables, quoting (single/double/backtick/`$()`), expansion (parameter, command, arithmetic, brace, tilde, glob), special vars (`$?`, `$#`, `$@`, `$*`, `$$`, `$!`, `$0`).
- Control: if/elif/else, test `[ ]` vs `[[ ]]`, case, for/while/until loops, break/continue, `select`.
- Functions, arguments, return codes, local vars, `set -euo pipefail`, IFS.
- I/O: redirection (`>`, `>>`, `2>`, `&>`, `<`, here-doc `<<`, here-string `<<<`), pipes, `tee`, `/dev/null`, file descriptors.
- Text processing: `grep`/`egrep` (regex), `sed`, `awk`, `cut`, `sort`, `uniq`, `tr`, `wc`, `head`/`tail`, `xargs`, `find`, `jq` (JSON), `yq` (YAML).
- Process control in scripts: subshells, background jobs, `wait`, `trap` for cleanup, exit codes, signal handling.
- Robustness: idempotency, error handling, logging, dry-run flags, argument parsing (`getopts`), ShellCheck linting.
- Cron: crontab syntax, `@reboot`, environment in cron, logging cron output.
- 🧪 Labs: log-rotation script; service healthcheck with retry/backoff; bulk file rename; parse JSON API output with jq; a backup script with trap cleanup.
- 🎯 `set -euo pipefail` meaning; difference `[ ]` vs `[[ ]]`; `$@` vs `$*`; write a retry loop on a whiteboard.

### M5-Config — YAML / JSON / TOML / Markup 🔴
- **YAML:** syntax, indentation rules, scalars, lists, maps, multi-doc (`---`), anchors & aliases (`&`/`*`), merge keys, block vs flow style, multiline (`|` literal, `>` folded), gotchas (Norway problem, tabs, type coercion). Used by: k8s, Ansible, GitHub Actions, Helm, Compose.
- **JSON:** types, strict syntax, JSON Schema, JSONPath, parsing with jq, JSON vs YAML tradeoffs.
- **TOML:** tables, arrays, used by pyproject.toml/Cargo.
- **HCL** (Terraform), **Jsonnet/Cue** (awareness), **INI/env files**, **dotenv**.
- 🎯 YAML anchors; why YAML indentation bugs happen; convert JSON↔YAML mentally.

---

## 4. PROGRAMMING — PYTHON (PRIMARY) & GO (SECONDARY)

> You are not becoming a full backend engineer. Target = **fluent enough to automate, build tools/APIs, write a k8s controller-lite, pass a coding round, and read others' code.** Python is your primary (MLOps/DevOps lingua franca); Go is your secondary (cloud-native tooling, operators, performance).

### M5-Py — Python for Platform / DevOps / MLOps 🔴

**Tier 0 — Absolute basics (start here if new to Python — Phase 0)**
- Setup & run: install Python, REPL, run a script, `print()`, `input()`, comments, indentation/whitespace rules.
- **Variables & assignment**, naming, dynamic typing, multiple assignment, constants by convention.
- **Operators:** arithmetic (`+ - * / // % **`), comparison (`== != < > <= >=`), logical (`and or not`), membership (`in`/`not in`), identity (`is`), assignment (`+=` …), bitwise (awareness).
- **Conditionals:** `if` / `elif` / `else`, nested, ternary.
- **Loops:** **`for`** (over ranges/sequences), **`while`**, `range`, `enumerate`, `zip`, `break` / `continue` / `else`-on-loop, nested loops.
- **Core collections (create/index/slice/iterate/mutate + common methods):** **list**, **dict**, **set**, **tuple** — and when to use each.
- **Strings:** literals, f-strings, indexing/slicing, common methods, immutability.
- **Functions:** `def`, parameters/arguments, `return`, default args, calling, simple scope.
- Basic I/O: reading/writing a file with `open`/`with`; simple `try/except`.
- 🧪 FizzBuzz, reverse a string, count word frequency (dict), find max/duplicates (set) — write these without help.

**Tier 1 — Core language (must be fluent)**
- Execution model: interpreter, bytecode, CPython, `__pycache__`, REPL, `if __name__ == "__main__"`.
- Types: int/float/bool/str/bytes, None, type system, dynamic typing, mutability, `id()`/`is` vs `==`, truthiness.
- Data structures: list, tuple, dict, set, frozenset — operations, complexity, when to use which; comprehensions (list/dict/set/generator); unpacking, `*args`/`**kwargs`, slicing.
- Strings: f-strings, methods, encoding/decoding, bytes vs str, regex (`re`).
- Control flow: if/elif/else, for/while, `enumerate`, `zip`, `range`, walrus `:=`, match-case.
- Functions: positional/keyword/default args, `*args`/`**kwargs`, lambdas, first-class functions, closures, scope (LEGB), `nonlocal`/`global`, recursion.
- OOP: classes, `__init__`, instance/class/static methods, properties, inheritance, MRO, `super()`, dunder methods, dataclasses, `__slots__`, abstract base classes, composition over inheritance, SOLID.
- Modules/packages: import system, `__init__.py`, relative vs absolute imports, `sys.path`, namespace packages, project layout (src layout).

**Tier 2 — Idioms & internals (interview signal)**
- Iterators & generators (`yield`, lazy evaluation, generator expressions), `itertools`.
- Decorators (function & class, with args, `functools.wraps`, `lru_cache`).
- Context managers (`with`, `__enter__`/`__exit__`, `contextlib`).
- Error handling: exceptions hierarchy, try/except/else/finally, custom exceptions, EAFP vs LBYL, `raise from`.
- Typing: type hints, `typing` module, generics, `Optional`/`Union`/`Literal`, Protocols, mypy.
- Memory & internals: reference counting, garbage collection (cyclic GC), `__slots__`, **GIL** (what/why/impact), interning.
- Concurrency: threading (I/O bound), multiprocessing (CPU bound), `concurrent.futures`, `asyncio` (event loop, coroutines, `async`/`await`, tasks, `gather`), when to use each.

**Tier 3 — The platform/DevOps stdlib & ecosystem (the actual job)**
- Env & packaging: venv, pip, `requirements.txt`, **poetry**, **uv** (the 2026 standard, Rust-based), pyproject.toml, pipx, wheels, semantic versioning, dependency pinning/lockfiles.
- OS interaction: `os`, `sys`, `pathlib`, `shutil`, `subprocess` (run, args, capture, pipes, security), `argparse`, **click/typer** (CLIs), `logging` (handlers, formatters, levels, structured logging).
- Files/data: `json`, `yaml` (PyYAML), `csv`, `configparser`, `tomllib`, serialization, `pickle` (and its dangers).
- HTTP & APIs: `requests`/`httpx`, `urllib`, building APIs with **FastAPI** (routing, dependency injection, middleware, background tasks), **pydantic** (v2, validation, settings), uvicorn, async endpoints.
- Cloud & infra SDKs: **boto3** (clients vs resources, paginators, waiters, sessions, error handling), **kubernetes** python client, **docker** SDK, GCP/Azure SDK awareness.
- Testing: **pytest** (fixtures, parametrize, markers, conftest), mocking (`unittest.mock`, monkeypatch), coverage, tox, property-based (hypothesis), test pyramid.
- Quality: black, ruff, isort, mypy, pre-commit, pylint.
- Data/ML libs (for MLOps): numpy, pandas basics, and awareness of torch/tensorflow/transformers (M19/M23).
- 🧪 Labs: CLI that lists/audits k8s pods via client; FastAPI service with /health + Prometheus /metrics; boto3 script to tag untagged EC2/S3; a pytest suite with mocked AWS (moto).
- 🎯 GIL & how to bypass; list vs tuple vs set; generators vs lists (memory); decorators explained; asyncio vs threading vs multiprocessing; `is` vs `==`; how `with` works.

### M5-Go — Go for Infrastructure & Cloud-Native Tooling 🟡 (🔴 if JD names Go)

**Tier 0 — Absolute basics (start here if new to Go — Phase 0)**
- Setup & run: install Go, `go run file.go`, `go mod init`, project layout; `package main`, `func main()`, `import`, `fmt.Println`/`Printf` (+ format verbs `%v %s %d %T`).
- **Variables:** `var`, short declaration `:=`, **zero values**, `const`, **`iota`**, type inference, basic types (int, float64, string, bool, byte/rune).
- **Operators:** arithmetic, comparison, logical; no implicit type conversion (must convert explicitly).
- **Conditionals:** `if` (with init statement), `switch` (no fallthrough by default, type switch).
- **Loops:** **`for` is the ONLY loop** — C-style, while-style (`for cond {}`), infinite (`for {}`), and **`for ... range`** over slices/maps/strings; `break`/`continue`.
- **Functions:** params, **multiple return values**, named returns, `defer` (LIFO), variadic.
- **Collections:** **arrays vs slices** (`append`, `len`, `cap`, slicing), **maps** (`make`, comma-ok, `delete`), **structs** (fields, literals).
- **Pointers:** `&`/`*`, value vs pointer (no pointer arithmetic).
- **Error handling idiom:** functions return `error`; the `if err != nil { return err }` pattern.
- **First concurrency taste:** a **goroutine** (`go func(){...}()`), a **channel** (send/receive), and `sync.WaitGroup` to wait — "hello from N goroutines."
- 🧪 Port FizzBuzz + word-count to Go; launch 3 goroutines that print concurrently and wait for them.

**Tier 1 — Core**
- Syntax, packages, `go.mod`/modules, `go build/run/test/fmt/vet`, GOPATH vs modules.
- Types: basic types, zero values, type inference (`:=`), constants & iota, strings/runes/bytes.
- Composite types: arrays vs **slices** (len/cap, append, backing array, slicing gotchas, copy), **maps** (ordering, comma-ok, delete), structs (embedding, tags).
- Pointers (no pointer arithmetic), value vs reference semantics.
- Functions: multiple returns, named returns, variadic, closures, defer (LIFO, with args eval), first-class functions.
- Control flow: if/for (the only loop), switch (no fallthrough, type switch), labels.
- **Error handling:** error interface, explicit errors, `errors.Is`/`As`/`Unwrap`, `fmt.Errorf("%w")`, sentinel errors, custom error types, panic/recover (and when NOT to use).
- **Interfaces:** implicit satisfaction, empty interface/`any`, type assertions, type switches, interface design (small interfaces), `io.Reader`/`io.Writer`.
- Composition over inheritance, struct embedding, method sets (value vs pointer receivers).

**Tier 2 — Concurrency & runtime (Go's main interview area)**
- **Goroutines:** lightweight, vs OS threads, stack growth, `go` keyword, leaks.
- **Channels:** unbuffered vs buffered, send/receive, close, `range` over channel, nil channels, directional channels, deadlocks.
- **select:** multiplexing, default, timeouts (`time.After`), done channels.
- Patterns: worker pool, fan-in/fan-out, pipeline, semaphore, rate limiting, generator.
- **sync:** Mutex/RWMutex, WaitGroup, Once, Cond, atomic, `sync.Map`, `sync.Pool`.
- **context:** cancellation, deadlines, timeouts, values, propagation — critical for servers.
- Runtime: GMP scheduler (G/M/P), GC (concurrent mark-sweep), escape analysis, `GOMAXPROCS`, race detector (`-race`).

**Tier 3 — Systems & cloud-native**
- Systems: os/exec, signals (os/signal, graceful shutdown), file I/O, flags (`flag`, **cobra**/**viper** for CLIs).
- Networking: net/http (server, client, middleware, ServeMux), JSON marshaling/struct tags, **gRPC + protobuf**, context in handlers.
- Testing: table-driven tests, `testing` pkg, benchmarks, `httptest`, mocks/interfaces.
- Cloud-native: **client-go** (clientset, informers, listers, work queues), controller pattern, **CRDs**, **kubebuilder/Operator SDK** (reconcile loop), why Go dominates k8s/Docker/Terraform/Prometheus.
- 🧪 Labs: concurrent healthchecker with worker pool + context cancellation; a cobra CLI that wraps kubectl-like queries; a tiny controller that watches a resource and logs changes.
- 🎯 goroutine vs thread; channel vs mutex; how `select` works; what context cancellation does; value vs pointer receiver; nil channel behavior; explain GMP.

### When to use Python vs Go (interview-ready answer)
- **Python:** automation, glue, data/ML, fast iteration, MLOps pipelines, scripting, APIs where dev speed > raw perf.
- **Go:** long-running services/daemons, k8s operators/controllers, CLIs distributed as single binaries, high-concurrency network tools, performance-sensitive infra. Single static binary, fast startup, low memory.

### M5-Build — Two deliverables you must be able to ship: an API + a K8s Operator 🔴

> The two concrete artifacts these roles expect you to produce. Below is the **exact, ordered skill path** for each, in both languages. The language-fundamentals above (M5-Py / M5-Go) are prerequisites; this is the "now build the real thing" layer.

#### A) Build a production-ready REST/HTTP API
**Concepts (language-agnostic, learn once):**
- REST design: resources/nouns, HTTP verbs & status codes, idempotency, versioning (`/v1`), pagination, filtering, content negotiation.
- Request lifecycle: routing → middleware → validation → handler → service/business layer → data layer → serialized response.
- **Validation & schemas** (reject bad input at the edge), **error handling** (consistent error envelope, proper status codes).
- **AuthN/AuthZ**: API keys, JWT/OAuth2 bearer, middleware-based auth (cross-ref M16).
- **Middleware/cross-cutting**: logging, request IDs/correlation, CORS, rate limiting, timeouts, panic/exception recovery, gzip.
- **Config**: env-based config, secrets injection (12-factor).
- **Observability**: structured logs, `/health` + `/ready` endpoints, Prometheus `/metrics`, tracing (cross-ref M15).
- **Persistence**: connection pooling, migrations, repository pattern (cross-ref M17).
- **Testing**: unit + integration (spin up app + DB), contract tests, table-driven.
- **Packaging/deploy**: Dockerfile (multi-stage), graceful shutdown on SIGTERM, run on k8s with probes + HPA (cross-ref M10/M11), OpenAPI/Swagger docs.
- **API styles awareness**: REST vs **gRPC** (protobuf, streaming) vs GraphQL vs WebSockets — and when each.

**Python path (primary):** FastAPI app structure (routers, `APIRouter`, dependency injection via `Depends`) → **pydantic v2** models (request/response schemas, validators, `BaseSettings` for config) → async vs sync endpoints, `async def`, running with **uvicorn**/gunicorn workers → middleware (CORS, custom), exception handlers, background tasks → auth dependency (JWT decode) → SQLAlchemy/asyncpg + Alembic migrations → `prometheus-fastapi-instrumentator` for /metrics → pytest + `httpx`/`TestClient` → auto OpenAPI docs (`/docs`) → Dockerize + graceful shutdown (lifespan events).
- 🧪 **Build:** a CRUD API (e.g., a "deployments" or "models" registry) with pydantic validation, JWT auth, Postgres + Alembic, /health + /metrics, pytest suite, Dockerfile, deployed to kind with probes.

**Go path (secondary):** `net/http` + `ServeMux` (or chi/gin/echo) → handler funcs, `http.Handler` interface, middleware chaining → JSON marshal/unmarshal with struct tags + validation (`go-playground/validator`) → context propagation (timeouts, cancellation, request-scoped values) → graceful shutdown (`http.Server.Shutdown` on signal) → structured logging (`slog`), prometheus client `/metrics` → `database/sql` + `pgx`/`sqlx` + migrations (golang-migrate) → table-driven tests with `httptest` → multi-stage Docker build to a `scratch`/distroless image → optional **gRPC** service (protobuf, server/client, interceptors = middleware).
- 🧪 **Build:** the same CRUD service in Go with chi/gin, validator, pgx, graceful shutdown, /metrics, httptest suite, sub-20MB image.

**🎯** REST design & status codes; idempotency; how you do auth in an API; how you validate input; graceful shutdown; sync vs async (Py) / goroutine-per-request (Go); REST vs gRPC; how you'd add observability to an API.

#### B) Build a Kubernetes Operator / Controller
**Concepts (learn once — this is the heart of platform engineering):**
- **The operator pattern**: encode human operational knowledge as software; extend the k8s API with your own resource + a controller that drives reality toward the spec.
- **CRD (CustomResourceDefinition)**: group/version/kind, `spec` (desired) vs `status` (observed), OpenAPI v3 schema validation, additionalPrinterColumns, subresources (`/status`, `/scale`), short names, conversion webhooks (multi-version).
- **The reconcile loop**: declarative, **level-triggered** (not edge-triggered) — always reconcile to desired state, must be **idempotent**, handle "object not found" (deleted), requeue on error/after-interval (`RequeueAfter`).
- **watch → informer → work queue → reconcile**: informers (cached, shared) watch resources, enqueue keys; work queue dedups + rate-limits; reconcile pulls from queue. Understand **cache/lister vs live client**.
- **Owner references & garbage collection**: set the CR as owner of created child resources so they're cleaned up automatically; controller-owns-resources pattern.
- **Finalizers**: run cleanup logic before a CR is deleted (pre-delete hooks), remove finalizer when done.
- **Status & conditions**: report state back via `status` subresource, standard Condition types (Ready/Progressing/Degraded), events (`recorder.Event`).
- **RBAC for the controller**: ServiceAccount + Role/ClusterRole with exactly the verbs/resources it touches (cross-ref M11 RBAC); least privilege.
- **Leader election** (run multiple replicas, only one active), **metrics**, **health/ready probes** for the manager, **graceful shutdown**.
- **Admission/validation/conversion webhooks** (awareness → senior): mutating/validating webhooks, cert management.
- **Operational concerns**: rate limiting/backoff, avoiding hot loops, observability of reconciles, testing against a fake API server.

**Go path (the industry standard — use this if you can):** **kubebuilder** (or **Operator SDK**) scaffolds the project → define the CRD as a Go struct (`+kubebuilder:` markers generate the CRD YAML + RBAC) → implement `Reconcile(ctx, req)` using **controller-runtime** (`client.Client`, `Get`/`Create`/`Update`/`Patch`, `SetControllerReference`, `ctrl.Result{RequeueAfter}`) → manage owned resources (e.g., your CR creates a Deployment + Service) → update `.status` + conditions → add finalizers for cleanup → generate manifests (`make manifests`, `make install`, `make deploy`) → write controller tests with **envtest** (real API server, no kubelet) → package/deploy the controller as a Deployment. Under the hood it's still **client-go** (clientset, informers, listers, work queues) — know that layer too.
- 🧪 **Build:** a `kubebuilder` operator with a CRD like `kind: AppService` whose spec (image, replicas, port) makes the controller create+own a Deployment + Service, reflect readiness in `.status`, and clean up via finalizer. Bonus: emit Prometheus metrics + events.

**Python path (valid alternative — great for MLOps teams):** **Kopf** (Kubernetes Operator Pythonic Framework) — decorator-based handlers (`@kopf.on.create/update/delete/resume`, `@kopf.timer`, `@kopf.on.field`), uses the **kubernetes** python client to create/patch child resources, set status (`patch.status[...]`), built-in finalizers, retries/backoff, idempotency, diffing; package as a Deployment with RBAC. (Alternatives: raw `kubernetes` client + a watch loop; or **Metacontroller** for webhook-style controllers.) Apply the same CRD/reconcile/owner-ref/finalizer concepts above.
- 🧪 **Build:** the same `AppService` operator in Kopf — on create/update reconcile a Deployment+Service, write `.status.ready`, finalizer-based cleanup.

**🎯** what is the operator pattern / why use it; CRD spec vs status; what reconcile does & why it must be idempotent & level-triggered; informer/work-queue/cache flow; owner references & GC; what a finalizer is for; how the controller gets RBAC; how you'd test an operator (envtest); kubebuilder vs Kopf and when each.

---

## 5. (reserved — see M6 for DSA)

## 6. M6 — DATA STRUCTURES & ALGORITHMS (CODING ROUND) 🔴

> Platform/DevOps/MLOps coding rounds are usually **easy–medium** (not hard FAANG algo). Goal: solve medium problems cleanly, **state complexity**, write idiomatic code in Python (or Go). Do **2 problems/day** during the sprint, by pattern. Pick ~3–5 per pattern from LeetCode.
>
> 📌 **Prerequisites (do in Phase 0):** you must be able to write basic Python/Go (M5-Py/M5-Go Tier 0) and understand **§6.1 complexity** *before* starting the patterns. Learn 6.1 first — every problem below requires you to state time/space complexity.

### 6.1 Complexity foundation — **learn this BEFORE any DSA problem (Phase 0)**
- Big-O, Big-Θ, Big-Ω; time vs space; amortized analysis; best/avg/worst.
- Complexity of every core data structure operation (array, hashmap, set, stack, queue, heap, tree, graph).
- Recurrence relations basics; how to estimate from constraints (n≤10^4 → O(n²) ok; n≤10^6 → O(n log n)).

### 6.2 Patterns (study in this order — each is a day's interleave)
1. **Arrays & Hashing** — frequency maps, two-sum, group anagrams, contains-duplicate, top-K (with heap), prefix sums.
2. **Two Pointers** — sorted two-sum, valid palindrome, container with most water, 3-sum, remove duplicates.
3. **Sliding Window** — longest substring w/o repeat, max sum subarray size k, min window substring, longest repeating char replacement.
4. **Stack** — valid parentheses, min stack, daily temperatures, eval RPN, monotonic stack.
5. **Queue / Deque** — implement queue with stacks, sliding window maximum, rotting oranges (BFS).
6. **Binary Search** — classic, on answer space, search rotated array, first/last position, koko eating bananas.
7. **Linked List** — reverse, detect cycle (Floyd), merge two lists, remove nth from end, LRU cache (hashmap+DLL).
8. **Trees** — DFS (pre/in/post), BFS/level-order, max depth, invert, validate BST, lowest common ancestor, diameter, serialize/deserialize.
9. **Tries** — implement trie, word search, autocomplete.
10. **Heaps / Priority Queue** — kth largest, merge k sorted lists, top-k frequent, median from stream.
11. **Backtracking** — subsets, permutations, combinations, N-queens, word search, palindrome partitioning.
12. **Graphs** — adjacency list/matrix, BFS/DFS, number of islands, clone graph, course schedule (topo sort/cycle detect), Dijkstra, union-find, connected components.
13. **Dynamic Programming (basics)** — climbing stairs, house robber, coin change, longest common subsequence, 0/1 knapsack, edit distance, LIS. (DevOps rounds rarely go hard DP — know the top ~8.)
14. **Greedy** — interval scheduling, merge intervals, jump game, gas station.
15. **Bit Manipulation** — XOR tricks, single number, counting bits, power of two.
16. **Math** — GCD/LCM, sieve of Eratosthenes, modular arithmetic, fast power.

### 6.3 DevOps/SRE-flavored coding (these actually show up)
- Parse log files, count/aggregate (hashmap), find top-N error sources.
- Rate limiter (token bucket / sliding window log) — design + code.
- LRU / LFU cache implementation.
- Parse and validate config (JSON/YAML), flatten nested dict.
- Retry with exponential backoff + jitter.
- Producer/consumer with bounded queue (concurrency).
- Schedule/interval merge (maintenance windows).
- Implement a simple in-memory key-value store with TTL.
- Topological sort of service dependencies (DAG) — deploy order.
- Mini "kubectl-like" CLI parsing.

### 6.4 How to practice (retention)
- Solve → if stuck >25 min, read solution → **re-implement from scratch next day (spaced)** → re-solve the same problem on Day+7.
- Always say out loud: brute force → optimize → complexity → edge cases → test. Practicing the *narration* is half the interview.
- Keep a "patterns" flashcard deck: front = problem cue, back = pattern + template.

---

## 7. CLOUD & INFRASTRUCTURE

### M9 — AWS (primary cloud) 🔴

**Global concepts:** regions, availability zones, edge locations, shared responsibility model, the Well-Architected Framework (6 pillars: operational excellence, security, reliability, performance, cost, sustainability), Free Tier, billing.

**IAM (most-tested):** users, groups, **roles**, policies (identity-based, resource-based, managed vs inline), policy JSON (Effect/Action/Resource/Condition/Principal), policy evaluation logic (explicit deny > allow), **STS** & `AssumeRole`, instance profiles, **IRSA** (IAM Roles for Service Accounts — EKS), OIDC federation, permission boundaries, SCPs (Organizations), access keys vs roles, least privilege, MFA, root account hygiene, Access Analyzer.

**Networking:** **VPC**, subnets (public/private/isolated), route tables, **internet gateway**, **NAT gateway/instance**, **security groups** (stateful, allow-only) vs **NACLs** (stateless, ordered, allow+deny), elastic IP, ENI, VPC peering, transit gateway, **VPC endpoints** (gateway: S3/DynamoDB; interface/PrivateLink), VPC flow logs, Route 53 (hosted zones, routing policies: simple/weighted/latency/failover/geo), Direct Connect/VPN (awareness).

**Compute:** **EC2** (instance types/families, AMI, user data, instance metadata IMDSv2, spot/on-demand/reserved/savings plans, placement groups, ASG + launch templates), **Lambda** (event-driven, cold starts, concurrency, layers, limits), ECS/Fargate (awareness), Elastic Beanstalk (awareness).

**Containers/K8s:** **ECR** (registry, lifecycle policies, scanning), **EKS** (control plane, managed node groups vs Fargate vs self-managed, VPC CNI, IRSA, add-ons, cluster autoscaler/Karpenter, EKS upgrades), App Mesh (awareness).

**Storage:** **S3** (buckets, objects, storage classes — Standard/IA/One Zone/Glacier/Deep Archive/Intelligent-Tiering, lifecycle, versioning, encryption SSE-S3/SSE-KMS/SSE-C, bucket policies vs ACLs, presigned URLs, static hosting, event notifications, replication, consistency model), **EBS** (volume types gp3/io2/st1, snapshots, encryption, multi-attach), **EFS** (NFS, multi-AZ), **FSx**, Storage Gateway (awareness).

**Databases:** **RDS** (engines, Multi-AZ vs read replicas, backups, parameter groups, failover), **Aurora** (serverless, global), **DynamoDB** (partition/sort key, GSI/LSI, capacity modes, DAX, streams), ElastiCache (Redis/Memcached), Redshift (awareness), OpenSearch.

**Messaging/eventing:** SQS (standard vs FIFO, DLQ, visibility timeout), SNS (pub/sub, fan-out), EventBridge, Kinesis (streams vs firehose), Step Functions.

**Observability:** CloudWatch (metrics, logs, alarms, dashboards, Logs Insights, agent), X-Ray, CloudTrail (audit), Config (compliance).

**Security services:** KMS (CMK, envelope encryption, rotation), Secrets Manager vs SSM Parameter Store, ACM (certs), WAF, Shield, GuardDuty, Inspector, Macie, Security Hub.

**IaC/automation:** CloudFormation (templates, stacks, change sets, drift, nested stacks) vs Terraform; CDK; AWS CLI (profiles, `--query` JMESPath, pagination), SDKs.

**Cost:** Cost Explorer, Budgets, tagging strategy, Savings Plans vs Reserved, spot, rightsizing, S3 storage class analysis, Compute Optimizer.

**AWS AI/ML & GenAI services (🔴 for MLOps/AI-cloud roles — the JD's "AWS + AI/ML"):**
- **SageMaker (the core ML platform — know the suite):** Studio (IDE), Notebook instances; **Training jobs** (built-in algos, bring-your-own-container, distributed training, spot training, managed warm pools, Hyperparameter Tuning/AMT); **Processing jobs** (preprocessing/eval); **Endpoints** — real-time, **serverless inference**, **asynchronous inference**, **batch transform**, multi-model & multi-container endpoints, autoscaling, shadow/canary deployment; **Model Registry** (versions, approval status), **SageMaker Pipelines** (CI/CD for ML DAGs), **Feature Store** (online/offline), **Model Monitor** (data/quality/bias/drift), **Clarify** (bias & explainability), **Ground Truth** (labeling), **JumpStart** (pre-trained/foundation models), **Data Wrangler**, **Inference Recommender**, **Edge/Neo** (compile/optimize). IAM/IRSA + VPC for SageMaker.
- **Amazon Bedrock (managed GenAI — increasingly asked):** foundation models (Anthropic Claude, Llama, Titan, etc.), **Knowledge Bases** (managed RAG + vector store via OpenSearch Serverless/pgvector/Pinecone), **Agents** (tool use/orchestration), **Guardrails** (safety/PII), model **fine-tuning & custom models**, provisioned throughput, model evaluation, Bedrock + IAM/PrivateLink. (vs SageMaker JumpStart — managed API vs self-managed.)
- **AI services (managed, API-driven):** Comprehend (NLP), Rekognition (vision), Textract (OCR/docs), Transcribe (speech→text), Polly (text→speech), Translate, Kendra (enterprise search), Personalize (recommendations), Forecast, Lex (chatbots), Amazon Q (assistant), Fraud Detector.
- **GPU/accelerators:** GPU instance families (P4/P5 = A100/H100, G5/G6 = L4/A10), **Inferentia/Trainium** (custom AI chips), Elastic Fabric Adapter (EFA) for distributed training, capacity blocks/reservations.
- **Data/analytics (ML data plane):** Glue (ETL/catalog), Athena (query S3), EMR (Spark), Kinesis (streaming), MSK (managed Kafka), Redshift, Lake Formation, OpenSearch (incl. vector engine), S3 as data lake, Step Functions (orchestration).
- 🎯 SageMaker training job vs endpoint vs batch transform; SageMaker vs Bedrock vs EKS-self-hosted for serving; how Bedrock Knowledge Bases do RAG; Inferentia/Trainium vs GPU; when managed AI service vs custom model.

- 🧪 Labs: build a VPC (2 AZ, public+private, NAT) by hand + via Terraform; launch EC2 in private subnet, reach it via SSM; deploy to EKS; set up S3 with lifecycle + encryption + presigned URL; create an IAM role with least-privilege and assume it; deploy a model to a SageMaker endpoint (or call Bedrock) from a boto3 script.
- 🎯 SG vs NACL; IAM role vs user vs policy; how IRSA works; S3 consistency & storage classes; NAT gateway purpose & cost; Multi-AZ vs read replica; how would a pod in EKS get AWS permissions.

> **OpenShift note (if JD mentions it):** OpenShift = enterprise k8s distro by Red Hat. Know the deltas: Routes (vs Ingress), `oc` CLI, Projects (namespaces++), SCCs (Security Context Constraints, stricter than PSA), ImageStreams, BuildConfigs/S2I (source-to-image), DeploymentConfigs vs Deployments, integrated registry, Operators/OperatorHub. Everything k8s applies; these are additions.

### M9b — GCP & Azure (multi-cloud literacy + their ML platforms) 🟡

> AWS is your depth. For GCP/Azure: **learn the service-to-service mapping** so you can say "X on AWS = Y on GCP = Z on Azure" and discuss either intelligently. Go deeper on whichever a specific JD names. The concepts (IAM, VPC, k8s, IaC, MLOps) transfer 1:1 — only names and quirks change.

**Cross-cloud equivalence map (memorize this table — it's the highest-leverage thing here):**
| Concept | AWS | GCP | Azure |
|---|---|---|---|
| Managed K8s | EKS | **GKE** (Autopilot/Standard) | **AKS** |
| VMs | EC2 | Compute Engine | Azure VMs / VMSS |
| Serverless fn | Lambda | Cloud Functions / Cloud Run | Azure Functions / Container Apps |
| Object storage | S3 | Cloud Storage (GCS) | Blob Storage |
| Identity | IAM | Cloud IAM | Entra ID (AAD) + RBAC |
| Network | VPC | VPC | VNet |
| Managed SQL | RDS/Aurora | Cloud SQL / AlloyDB / Spanner | Azure SQL / Cosmos DB |
| Secrets | Secrets Mgr/SSM | Secret Manager | Key Vault |
| Registry | ECR | Artifact Registry | ACR |
| Monitoring | CloudWatch | Cloud Monitoring/Logging (Ops Suite) | Azure Monitor / Log Analytics |
| IaC native | CloudFormation | Deployment Mgr / Config Controller | ARM / Bicep |
| **ML platform** | SageMaker | **Vertex AI** | **Azure ML** |
| **Managed GenAI** | Bedrock | Vertex AI (Model Garden, Gemini) | **Azure OpenAI** + AI Foundry |
| Data warehouse | Redshift | **BigQuery** | Synapse / Fabric |
| Pub/sub | SNS/SQS | Pub/Sub | Service Bus / Event Grid |
| Workflow ML | SageMaker Pipelines | Vertex Pipelines (KFP) | Azure ML Pipelines |

**GCP specifics worth knowing:** project/folder/org hierarchy, service accounts + **Workload Identity** (= IRSA), **GKE** (Autopilot, Workload Identity, node pools), **BigQuery** (serverless analytics, the flagship), **Vertex AI** (Training, Endpoints, Pipelines (Kubeflow-based), Feature Store, Model Registry, Model Garden, **Gemini** API, Agent Builder, Vector Search/Matching Engine), Cloud Run (serverless containers), `gcloud`/`gsutil`/`bq` CLIs, Anthos (hybrid).

**Azure specifics worth knowing:** subscriptions/resource groups/management groups, **Entra ID** (formerly Azure AD) + managed identities (= IRSA), **AKS** (+ Azure CNI, workload identity), **Azure ML** (workspaces, compute clusters, endpoints, designer, MLflow-native, pipelines, model registry), **Azure OpenAI Service** (GPT/embeddings, content filters) + **Azure AI Foundry/AI Studio** (agents, RAG "On Your Data"), **AI Search** (vector + hybrid retrieval), **Bicep**/ARM, Azure DevOps (Pipelines/Repos/Boards — common in Azure shops), `az` CLI.

- 🎯 map any AWS service to its GCP/Azure equivalent; Workload Identity vs IRSA vs Managed Identity; Vertex AI vs SageMaker vs Azure ML; Azure OpenAI vs Bedrock; BigQuery's serverless model; why an org might be multi-cloud (and the cost/complexity tradeoff).

### M10 — Containers & Docker 🔴
- **Fundamentals:** container vs VM, namespaces + cgroups recap, OCI spec, container runtimes (containerd, runc, CRI-O, Docker Engine), image vs container.
- **Images:** layers, union filesystem (overlayfs), image digests/tags, base images (alpine, distroless, scratch, ubuntu/debian-slim), multi-arch (buildx).
- **Dockerfile:** instructions (FROM, RUN, COPY vs ADD, CMD vs ENTRYPOINT, ENV, ARG, WORKDIR, EXPOSE, VOLUME, USER, HEALTHCHECK, LABEL), layer caching, build context, `.dockerignore`, **multi-stage builds**, minimizing layers/size, non-root user, pinning versions.
- **Runtime:** `docker run` flags (-d, -p, -v, -e, --name, --network, --restart, --rm, resource limits), exec, logs, inspect, stats, cp, exit codes, restart policies, init/PID 1 (zombie reaping, tini).
- **Networking:** bridge, host, none, overlay, macvlan; port publishing; DNS between containers; user-defined networks.
- **Storage:** volumes vs bind mounts vs tmpfs; named volumes; data persistence; volume drivers.
- **Registries:** Docker Hub, ECR/GCR/GHCR, push/pull, tags vs digests, auth, image signing (cosign), vulnerability scanning (Trivy/Grype), rate limits.
- **Security:** non-root, read-only rootfs, drop capabilities, no-new-privileges, user namespaces, secrets (not in ENV/layers!), minimal base images, SBOM, image provenance.
- **Compose:** services, networks, volumes, depends_on, healthchecks, env files, profiles — for local dev/multi-container.
- **Optimization:** build cache, BuildKit, cache mounts, layer ordering, smallest viable image, multi-stage.
- 🧪 Labs: multi-stage build (Go binary in scratch; Python in slim) < 50MB; break a container's PID 1 and observe zombies; scan an image with Trivy and fix a CVE; compose stack (app+db+redis).
- 🎯 CMD vs ENTRYPOINT; COPY vs ADD; how to shrink an image; why distroless; container vs VM; what is overlayfs; how do containers isolate.

### M11 — Kubernetes (the centerpiece — go deep) 🔴

**Architecture / control plane:**
- **API server** (REST, auth, admission, the only thing that talks to etcd), **etcd** (RAFT consensus, key-value, backup/restore, quorum, compaction), **scheduler** (filtering/predicates + scoring/priorities, binding), **controller-manager** (control loops, reconciliation), **cloud-controller-manager**.
- **Node components:** **kubelet** (pod lifecycle, PLEG, node status), **kube-proxy** (iptables/IPVS/eBPF modes), **container runtime** (containerd via CRI).
- Reconciliation loop / declarative model / desired vs actual state; the API object model (apiVersion, kind, metadata, spec, status); resourceVersion, generation, finalizers, owner references, garbage collection.

**Workloads:**
- **Pod** (one or more containers, shared net/IPC/storage, pause container, init containers, sidecars/ephemeral containers, lifecycle hooks postStart/preStop, termination grace period, restartPolicy).
- **ReplicaSet**, **Deployment** (rolling update: maxSurge/maxUnavailable, revision history, rollback, strategy RollingUpdate vs Recreate, pause/resume), **StatefulSet** (stable identity, ordered, volumeClaimTemplates, headless service, partition updates), **DaemonSet** (one per node, tolerations), **Job** (completions, parallelism, backoffLimit, activeDeadline) & **CronJob** (schedule, concurrencyPolicy, startingDeadline).

**Scheduling & placement:**
- requests vs limits, **QoS classes** (Guaranteed/Burstable/BestEffort), node selectors, **affinity/anti-affinity** (node & pod, required vs preferred), **taints & tolerations**, **topology spread constraints**, priority classes & preemption, pod disruption budgets, descheduler, resource quotas, limit ranges, overcommit, eviction (node-pressure), `nodeName`, static pods.

**Networking (drill every sub-item):**
- K8s network model (every pod gets an IP, no NAT pod-to-pod, flat network).
- **CNI** plugins (AWS VPC CNI — ENI/secondary IP/prefix delegation/WARM_* tuning; Calico — BGP/network policy; Cilium — eBPF, kube-proxy replacement, Hubble, L7 policy; Flannel — VXLAN overlay).
- **Services:** **ClusterIP** (virtual IP, internal), **NodePort** (30000–32767 on every node), **LoadBalancer** (cloud LB → NodePort), **ExternalName** (CNAME), **Headless** (`clusterIP: None`, DNS returns pod IPs, for StatefulSets). Service vs Pod IP, selectors.
- **Endpoints & EndpointSlices** (how a Service tracks backing pod IPs, readiness gating, scalability of EndpointSlices over Endpoints).
- **kube-proxy modes:** iptables (O(n) chains, probability LB), IPVS (O(1) hash, LB algos), eBPF (Cilium, sidecarless).
- **DNS / CoreDNS:** `<svc>.<ns>.svc.cluster.local`, pod DNS, SRV records, search domains & **ndots:5** problem, Corefile/plugins, headless DNS.
- **Ingress:** path/host routing, TLS termination, rules, default backend, annotations; **Ingress controllers** (nginx, AWS ALB/aws-load-balancer-controller, Traefik, HAProxy, Contour) — controller is required, Ingress object alone does nothing.
- **Gateway API** (next-gen: GatewayClass, Gateway, HTTPRoute/GRPCRoute/TLSRoute, role-oriented, replaces Ingress).
- **Network Policies** (default allow; default-deny with empty podSelector; ingress/egress rules; podSelector/namespaceSelector/ipBlock; requires CNI support — VPC CNI alone doesn't).
- Service mesh (Istio/Linkerd): sidecar vs sidecarless, mTLS, traffic shifting, retries/timeouts/circuit breaking, observability (cross-ref M2).

**Config & secrets:**
- **ConfigMaps** (env vars vs volume mounts, immutable, hot-reload caveats), **Secrets** (base64 NOT encryption, types: Opaque/tls/dockerconfigjson, encryption-at-rest with KMS, External Secrets Operator, Sealed Secrets), downward API, projected volumes, env from configMap/secret.

**Storage:**
- Volume types (emptyDir, hostPath, configMap, secret, projected, downwardAPI), **PV / PVC / StorageClass**, dynamic vs static provisioning, reclaim policy (Delete/Retain/Recycle), access modes (RWO/ROX/RWX/RWOP), volumeBindingMode (Immediate/WaitForFirstConsumer), **CSI drivers** (EBS/EFS/FSx), volume expansion, snapshots (VolumeSnapshot/Class/Content), StatefulSet volumeClaimTemplates.

**Autoscaling:**
- **HPA** (metrics: CPU/mem/custom/external, algorithm, behavior/stabilization, needs metrics-server), **VPA** (modes Off/Auto/Initial, conflicts with HPA), **Cluster Autoscaler** vs **Karpenter** (node provisioning, consolidation), **KEDA** (event-driven, scale-to-zero, scalers: SQS/Kafka/Prometheus/cron/HTTP).

**Security:**
- **RBAC** (Role/ClusterRole, RoleBinding/ClusterRoleBinding, verbs, resources, subjects, ServiceAccounts), **Pod Security Admission** (privileged/baseline/restricted; replaced PodSecurityPolicy), security context (runAsNonRoot, readOnlyRootFilesystem, drop capabilities, seccomp, AppArmor), admission controllers (validating/mutating webhooks, **OPA Gatekeeper/Kyverno**), image policy, secrets encryption, audit logging, service account tokens (projected, bound), supply chain.

**Cluster ops:**
- kubeconfig/contexts, `kubectl` (get/describe/logs/exec/port-forward/cp/apply/diff/explain/top/rollout/scale/drain/cordon/taint, `-o jsonpath`/`-o yaml`, `--dry-run`), namespaces, labels/annotations/selectors, field selectors, events, upgrades (control plane then nodes, drain/cordon), backup (etcd, Velero), multi-cluster, node maintenance.

**Extending k8s:**
- **CRDs**, custom controllers / **Operators** (reconcile loop, operator pattern, Operator SDK/kubebuilder), aggregated API servers, admission webhooks, finalizers, **Helm** & **Kustomize** (cross-ref M14).

**Debugging (live-troubleshooting round — practice out loud):**
- Pod states: Pending (scheduling/resources/PVC), ContainerCreating (image pull/mount), CrashLoopBackOff (app crash/probe/config), ImagePullBackOff (registry/auth/tag), OOMKilled (limits), Error, Completed, Evicted, Terminating-stuck (finalizers).
- Workflow: `kubectl get/describe pod` → events → `logs` (+ `--previous`) → `exec` → check probes/resources/configmaps/secrets → node pressure → networkpolicy/DNS → `kubectl debug`/ephemeral container.
- Network debug: is it DNS? (CoreDNS, ndots), is it the Service (endpoints empty?), is it NetworkPolicy, is it the Ingress controller, conntrack.
- 🧪 Labs: deploy app with all Service types + Ingress; break readiness probe & watch endpoints drop; cause CrashLoopBackOff & diagnose; OOMKill a pod by setting low limits; write a NetworkPolicy default-deny then allow one path; install metrics-server + HPA + load test; write a minimal CRD + controller (or use kubebuilder).
- 🎯 (high-frequency) the 4 Service types; ClusterIP vs Ingress; what are Endpoints/EndpointSlices; how does a request reach a pod (kube-proxy/iptables path); liveness vs readiness vs startup; what's in etcd & why quorum; Deployment rolling update knobs; StatefulSet vs Deployment; how Secrets are (not) secure; RBAC components; what happens when you `kubectl apply`; pod stuck Terminating — why; HPA vs VPA vs Cluster Autoscaler vs Karpenter.

### M12 — Terraform & IaC 🔴
- **IaC concepts:** declarative vs imperative, idempotency, immutable infra, drift, mutable vs immutable, push vs pull, Terraform vs CloudFormation vs Pulumi vs CDK vs Ansible (provisioning vs config mgmt).
- **Core:** providers, resources, data sources, **state** (what/why, state file contents, sensitive data), `terraform init/plan/apply/destroy/validate/fmt/show/output`, resource graph, dependency (implicit + `depends_on`).
- **State management:** **remote backend** (S3 + DynamoDB lock, Terraform Cloud, GCS), state locking, `terraform state` subcommands (list/show/mv/rm/pull/push), `import`, refresh, partial state, splitting state, sensitive outputs, secrets in state (don't commit!).
- **Variables & outputs:** input variables (types, defaults, validation, sensitive), `tfvars`, env vars `TF_VAR_`, locals, outputs, variable precedence.
- **Expressions/functions:** interpolation, conditionals, `for`/`for_each`, `count`, dynamic blocks, splat, functions (templatefile, lookup, merge, coalesce, try, jsonencode), type constraints.
- **Modules:** root vs child, module sources (local, registry, git), versioning, input/output, composition, DRY, module registry, when to modularize.
- **Meta-arguments:** count vs for_each (and the move between), lifecycle (create_before_destroy, prevent_destroy, ignore_changes, replace_triggered_by), provisioners (and why to avoid), provider aliases.
- **Workspaces** (and why teams often prefer directory/state separation instead), environments (dev/stage/prod) patterns.
- **Advanced/production:** `terraform import`, moving resources (`moved` blocks), drift detection, `-target` (and why it's a smell), `-refresh-only`, plan in CI, policy as code (Sentinel/OPA), Terragrunt (DRY, remote state, dependencies), testing (terratest, `terraform test`), pre-commit (tflint, tfsec/checkov), cost (infracost), CI/CD for Terraform (plan on PR, apply on merge, manual approval).
- 🧪 Labs: write a reusable VPC module; back state in S3+DynamoDB; import an existing resource; refactor count→for_each with `moved`; run tfsec + infracost in a pipeline.
- 🎯 how state works & team locking; count vs for_each; how to handle secrets; drift & how to fix; module versioning; `-target` why avoid; how to refactor without destroy; data source vs resource.

### M12b — Configuration Management (Ansible) & Image Building (Packer) 🟡
> Terraform **provisions** infra (the "what exists"); config management **configures** what's inside (the "how it's set up"). Many DevOps roles still expect Ansible. Provisioning vs config-management vs immutable-image is a classic interview distinction.
- **Ansible (agentless, push, idempotent):** inventory (static/dynamic), playbooks (plays, tasks, handlers), **modules** (apt/yum, copy/template, service, file, user, command/shell), **roles** (structure: tasks/handlers/templates/defaults/vars/files), variables & precedence, **facts** (gathering), **Jinja2 templates**, conditionals/loops (`when`, `loop`), **idempotency** (why it matters), **Ansible Vault** (secrets), tags, `ansible-galaxy`, collections, `ansible-lint`, check/diff mode, error handling (`block/rescue/always`), connection (SSH/WinRM), use with dynamic cloud inventory.
- **Config-mgmt landscape (awareness):** Ansible vs **Chef/Puppet/SaltStack** (push vs pull, agent vs agentless, declarative vs procedural); where each fits; why immutable infra + containers reduced its scope.
- **Packer (immutable machine/AMI images):** templates (HCL), builders, provisioners (shell/Ansible), post-processors; **golden image** pipeline; bake-vs-fry; Packer + Ansible + Terraform together (build image → provision infra → minimal runtime config).
- **The three approaches (be able to contrast):** mutable config-mgmt (Ansible on running hosts) vs **immutable images** (Packer/Docker, replace not patch) vs **containers/k8s** (the modern default). When you'd still reach for Ansible (bootstrapping, edge/bare-metal, network devices, non-container legacy, one-off orchestration).
- 🧪 Labs: Ansible playbook+role to install/configure nginx idempotently with a Jinja2 template + Vault secret; Packer build of an AMI provisioned by that role; run `ansible-lint` + check mode.
- 🎯 Terraform vs Ansible (provision vs configure); idempotency in Ansible; roles vs playbooks; push vs pull config mgmt; mutable vs immutable infra; where config mgmt still matters in a container world.

### M13 — CI/CD 🔴
- **Concepts:** CI vs CD vs Continuous Deployment, pipeline stages (source→build→test→scan→package→publish→deploy→verify), artifacts, build reproducibility, fail-fast, shift-left, trunk-based vs release branches, blue-green vs canary vs rolling vs feature flags.
- **GitHub Actions (deep — most common):** workflows, events/triggers (push, pull_request, schedule, workflow_dispatch, workflow_call), jobs, steps, runners (hosted vs self-hosted), matrix builds, `needs` (job deps), secrets & variables, **OIDC to cloud (no long-lived keys)**, caching, artifacts upload/download, reusable workflows, composite actions, environments + protection rules + approvals, concurrency groups, permissions (GITHUB_TOKEN least privilege), service containers.
- **Other tools (awareness/compare):** GitLab CI (stages, runners, `.gitlab-ci.yml`), Jenkins (declarative/scripted pipelines, agents, plugins), CircleCI, Argo Workflows/Events, Tekton, Spinnaker.
- **Build & artifacts:** Docker image build in CI (buildx, cache), artifact registries (ECR, Artifactory, GHCR, Nexus), semantic versioning, immutable tags + digests, SBOM generation.
- **Quality gates:** unit/integration tests, coverage thresholds, lint, **security scanning** (SAST, DAST, dependency/SCA, container scan Trivy, IaC scan tfsec/checkov, secret scanning gitleaks), license checks.
- **Deploy strategies & safety:** environments/promotion, approvals, rollback, smoke tests, progressive delivery (canary + metrics analysis), DB migrations in pipelines, deployment windows.
- **Optimization:** caching, parallelism, monorepo (path filters, affected-only builds — the classic interview prompt), self-hosted runner autoscaling, pipeline as code, DRY with reusable workflows.
- **Security of the pipeline:** least-privilege tokens, OIDC, signed commits, protected branches, supply-chain (SLSA, provenance, cosign), no secrets in logs, ephemeral runners.
- 🧪 Labs: GH Actions pipeline build→test→trivy→push ECR→deploy; add OIDC role assumption; reusable workflow used by 2 repos; matrix test across Python versions; monorepo with path-filtered jobs.
- 🎯 design a monorepo pipeline avoiding full rebuilds; blue-green vs canary vs rolling; how to do secrets safely; how to roll back; SAST vs DAST vs SCA; OIDC vs static keys.

### M14 — GitOps, Helm, Kustomize 🔴
- **GitOps principles:** declarative, git as single source of truth, continuous reconciliation, pull-based deploy, drift detection & auto-heal, observability of desired vs live; vs traditional push CD.
- **ArgoCD:** Application & ApplicationSet, sync (manual/auto, prune, self-heal), sync waves & hooks (PreSync/Sync/PostSync), health & status, diff, rollback, app-of-apps pattern, projects (RBAC/restrictions), repo creds, multi-cluster, SSO, notifications, drift detection. (Flux CD as alternative: sources, kustomizations, helmreleases, image automation.)
- **Progressive delivery:** Argo Rollouts (canary, blue-green, analysis templates with metrics, automated rollback), Flagger.
- **Helm:** charts (Chart.yaml, values.yaml, templates/, _helpers.tpl, NOTES.txt), templating (Go templates, functions, pipelines, `if`/`range`/`with`), values overriding & hierarchy, `helm install/upgrade/rollback/template/lint/diff`, releases & revisions, repositories, dependencies/subcharts, hooks, library charts, OCI registries for charts, chart testing.
- **Kustomize:** bases & overlays, patches (strategic merge, JSON 6902), `kustomization.yaml`, generators (configMap/secret), name prefix/suffix, common labels/annotations, images transformer, vars, components; Helm vs Kustomize (templating vs overlay) and when to combine.
- 🧪 Labs: package an app as a Helm chart with values for dev/prod; same app via Kustomize overlays; deploy via ArgoCD with auto-sync + self-heal; trigger drift (kubectl edit) and watch it heal; Argo Rollouts canary with an analysis step.
- 🎯 GitOps vs push CD; how ArgoCD detects/heals drift; sync waves; Helm vs Kustomize; canary with automated rollback; how secrets are handled in GitOps (sealed/external secrets).

### M14b — Service Mesh (Istio / Linkerd) 🟡 (🔴 if JD names it / for platform roles)
> A mesh moves cross-cutting concerns (mTLS, retries, traffic shifting, observability) out of app code into the platform layer. Know **the architecture, the core CRDs, and when a mesh is worth its complexity** (and when it isn't — eBPF/Cilium or just an ingress can be enough).
- **Architecture:** **data plane** (per-pod **Envoy** sidecar proxies, or **ambient/sidecarless** with ztunnel + waypoint proxies) vs **control plane** (**istiod** — config distribution, certificate authority, service discovery); how sidecar injection works (auto via namespace label / manual), the init container + iptables redirect.
- **Traffic management (the core CRDs):** **VirtualService** (routing rules, match, weighted split for **canary/A-B**, fault injection, redirects, rewrites), **DestinationRule** (subsets, load-balancing policy, connection pool, **outlier detection** = circuit breaking), **Gateway** (ingress/egress at mesh edge), **ServiceEntry** (register external services), **Sidecar** (scope/limit config), retries, timeouts, mirroring/shadow traffic, locality load balancing.
- **Security:** **mTLS** (auto, STRICT vs PERMISSIVE), **PeerAuthentication**, **AuthorizationPolicy** (L7 allow/deny, JWT via **RequestAuthentication**), SPIFFE/SPIRE identity, certificate rotation, zero-trust between services.
- **Observability:** automatic L7 metrics (golden signals) to Prometheus, distributed tracing propagation, access logs, **Kiali** (mesh topology/visualization), Grafana dashboards — "free" telemetry without app changes.
- **Resilience features at mesh layer:** circuit breaking, outlier detection (eject bad endpoints), retries with budgets, timeouts, rate limiting (via Envoy/EnvoyFilter), fault injection (chaos).
- **Istio vs Linkerd vs Cilium Service Mesh:** Istio (most features, heavier, Envoy), Linkerd (lightweight, Rust micro-proxy, simpler, opinionated), **Cilium** (eBPF, sidecarless, L3-L7) — tradeoffs: features vs resource overhead vs operational complexity; **Gateway API** as the emerging standard interface.
- **When NOT to use a mesh:** small clusters, when ingress + NetworkPolicy + app-level retries suffice; the sidecar tax (latency, memory, CPU, upgrade pain) — hence ambient/eBPF trend.
- 🧪 Labs: install Istio (demo profile) on kind; inject sidecars; do a **90/10 canary** with VirtualService + DestinationRule subsets; enforce STRICT mTLS + an AuthorizationPolicy; break a service and watch outlier detection eject it; view the mesh in Kiali.
- 🎯 sidecar vs sidecarless/ambient; data plane vs control plane; how mTLS works in a mesh; VirtualService vs DestinationRule; how you'd do a canary with Istio; circuit breaking/outlier detection; Istio vs Linkerd vs Cilium; when a mesh is *not* worth it.

---

## 8. OPERATIONS

### M15 — Observability & Monitoring 🔴
- **Pillars:** metrics, logs, traces (+ events/profiles as emerging 4th/5th); monitoring vs observability; white-box vs black-box; cardinality.
- **Methodologies:** **RED** (Rate, Errors, Duration — for services), **USE** (Utilization, Saturation, Errors — for resources), Four Golden Signals (latency, traffic, errors, saturation).
- **Metrics / Prometheus:** data model (metric name + labels), **metric types** (counter, gauge, histogram, summary), exposition format, **scraping** (pull model, targets, service discovery, relabeling), **PromQL** (selectors, rate/irate, aggregation operators, `by`/`without`, histogram_quantile, offset, subqueries, recording rules), exporters (node_exporter, kube-state-metrics, cAdvisor, blackbox), pushgateway (and when not to), federation, remote write, Thanos/Cortex/Mimir (long-term/HA), Prometheus Operator/ServiceMonitor.
- **Visualization:** Grafana (datasources, dashboards, panels, variables, alerting, provisioning as code).
- **Alerting:** Alertmanager (routing, grouping, inhibition, silences, receivers), alert design (symptom-based not cause-based, actionable, runbooks), on-call, paging vs ticket, alert fatigue.
- **Logging:** structured logging (JSON), log levels, correlation IDs, the stack — **ELK/Elastic** (Elasticsearch, Logstash/Fluentd/Fluent Bit, Kibana), **Loki** (label-based, Grafana), log shipping/agents, sampling, retention, PII scrubbing, centralized logging in k8s (DaemonSet collectors).
- **Tracing:** distributed tracing concepts (trace, span, context propagation, baggage), **OpenTelemetry** (SDK, collector, OTLP, auto-instrumentation), Jaeger/Tempo/Zipkin, sampling (head vs tail), span attributes.
- **SLI/SLO/SLA & error budgets:** definitions, choosing SLIs, error budget policy, burn-rate alerting, SLO-based alerting.
- **APM / commercial:** Datadog (metrics/APM/logs/dashboards/monitors), New Relic, Grafana Cloud (awareness).
- **eBPF observability:** Cilium/Hubble, Pixie (awareness, senior signal).
- 🧪 Labs: instrument a FastAPI/Go app with Prometheus client (RED metrics) + a histogram; Grafana dashboard + an SLO + burn-rate alert; ship logs with Fluent Bit to Loki; add OTel tracing across two services.
- 🎯 metrics vs logs vs traces; counter vs gauge vs histogram; what to alert on; RED vs USE; what's an SLO/error budget; high cardinality problem; how histogram_quantile works.

### M16 — Security & DevSecOps 🔴
- **Foundations:** CIA triad, authn vs authz, least privilege, defense in depth, zero trust, shared responsibility, threat modeling (STRIDE), attack surface.
- **AuthN/AuthZ:** OAuth2 (flows: authorization code + PKCE, client credentials), OIDC, JWT (structure, signing, validation, expiry, refresh), SAML (awareness), API keys, mTLS, RBAC/ABAC, SSO, MFA.
- **Secrets management:** **HashiCorp Vault** (KV, dynamic secrets, transit, leasing, auth methods, policies), AWS Secrets Manager / SSM, **External Secrets Operator**, **Sealed Secrets**, SOPS, KMS envelope encryption, secret rotation, never-in-git, detecting leaked secrets (gitleaks, trufflehog).
- **Supply chain security:** SBOM (SPDX/CycloneDX), image signing (**cosign/sigstore**), provenance/attestations, **SLSA** levels, dependency pinning, lockfiles, private registries, base image hygiene, verifying signatures in admission.
- **Scanning:** SAST (semgrep, CodeQL), DAST, SCA/dependency (Dependabot, Snyk, OWASP dependency-check), container scanning (Trivy, Grype), IaC scanning (tfsec, checkov, kube-score, kubescape), secret scanning, license compliance.
- **Container/K8s security:** image minimization & non-root, read-only rootfs, drop capabilities, seccomp/AppArmor/SELinux, **RBAC**, **Pod Security Admission**, **NetworkPolicies**, admission control (**OPA Gatekeeper / Kyverno**), runtime security (Falco), secrets encryption at rest, namespace isolation, mTLS via mesh, CIS benchmarks, falco rules.
- **Cloud security:** IAM least privilege, no hardcoded keys (OIDC/roles), encryption in transit & at rest, KMS, security groups, GuardDuty/Inspector, CloudTrail auditing, config compliance, public-bucket prevention.
- **App security:** OWASP Top 10 (injection, broken auth, XSS, SSRF, broken access control, misconfig, vulnerable deps...), input validation, parameterized queries, CSRF, security headers, rate limiting, TLS everywhere.
- **Compliance/governance:** SOC2/ISO27001/PCI/GDPR awareness, policy as code, audit logging, change management, separation of duties (the "risk & controls" the JD mentions).
- **Incident response:** detection, containment, eradication, recovery, postmortem; secret-leak playbook (rotate, revoke, audit, rotate dependents).
- 🧪 Labs: scan an image + IaC in CI and fix findings; set up External Secrets from AWS SM; enforce a Kyverno/Gatekeeper policy (no `:latest`, must-run-as-nonroot); sign an image with cosign and verify on admission; rotate a leaked secret end-to-end.
- 🎯 OAuth2 vs OIDC vs JWT; how to manage secrets in k8s; supply-chain attack & SLSA; how to enforce policy across a cluster; least-privilege IAM example; a secret leaked — what now.

### M17 — Databases & Data Persistence 🟡 (🔴 the basics + vector DBs)
- **17.1 Relational/SQL:** data model, normalization (1NF–3NF) & denormalization, keys (primary/foreign/composite), **joins** (inner/left/right/full/cross), aggregations (GROUP BY/HAVING), subqueries, CTEs, window functions, **indexing** (B-tree, hash, composite, covering, partial; when indexes hurt), query planning (EXPLAIN/ANALYZE), **transactions & ACID**, isolation levels (read uncommitted→serializable) & anomalies (dirty/non-repeatable/phantom), locking (row/table, optimistic/pessimistic, deadlocks), connection pooling, prepared statements. PostgreSQL specifics (MVCC, VACUUM, partitioning, extensions). MySQL awareness.
- **17.2 NoSQL:** types — **key-value** (Redis, DynamoDB), **document** (MongoDB), **wide-column** (Cassandra), **graph** (Neo4j); BASE vs ACID; when NoSQL > SQL; data modeling for access patterns; eventual consistency.
- **17.3 Caching & Redis:** patterns (cache-aside, write-through, write-behind, read-through), eviction policies (LRU/LFU/TTL), invalidation (the hard problem), Redis data types (string, hash, list, set, sorted set, streams, bitmap, HLL), pub/sub, persistence (RDB/AOF), clustering/replication, distributed locks (Redlock caveats), rate limiting with Redis.
- **17.4 Vector databases (AI-critical — JD calls this out):** **embeddings** (what they are, dimensions, models), **similarity metrics** (cosine, dot product, Euclidean), **ANN algorithms** (HNSW, IVF, IVF-PQ, ScaNN), exact vs approximate, indexing tradeoffs (recall vs latency vs memory), **products: pgvector, Pinecone, Weaviate, Milvus, Qdrant, Chroma, FAISS (library)**, metadata filtering, hybrid search (vector + keyword/BM25), chunking strategy impact, re-ranking; integration with RAG (cross-ref M21).
- **17.5 Operations:** replication (sync/async, primary-replica), sharding/partitioning, backups & PITR, failover & HA, migrations (flyway/liquibase/alembic), read replicas, scaling reads vs writes, CDC (Debezium), the CAP theorem applied.
- **17.6 Distributed data:** consistency models (strong/eventual/causal), quorum (R+W>N), consensus (Raft/Paxos awareness), 2PC/saga, idempotency.
- 🧪 Labs: write the 10 core SQL queries + EXPLAIN an index improvement; Redis cache-aside in front of a slow query; build a pgvector table, insert embeddings, do a similarity + hybrid query.
- 🎯 ACID & isolation levels; index tradeoffs; SQL vs NoSQL choice; cache invalidation strategies; what's an embedding & how vector search works; HNSW intuition; CAP theorem.

### M18 — SRE & Reliability Engineering 🟡
- **SRE fundamentals:** SRE vs DevOps, toil & toil reduction, error budgets, blameless culture, the SRE workbook concepts.
- **SLI/SLO/SLA:** define, measure, error budget policy, burn-rate (multi-window) alerting (cross-ref M15).
- **Reliability patterns:** redundancy, **failover**, health checks, **circuit breaker**, **retry with exponential backoff + jitter**, timeouts, bulkhead, rate limiting, load shedding, graceful degradation, idempotency, **backpressure**, fallback.
- **High availability:** active-active vs active-passive, multi-AZ, multi-region, quorum, leader election, replication, RPO/RTO, disaster recovery (backup/restore, pilot light, warm standby, hot/multi-site), chaos engineering (failure injection, game days).
- **Capacity & performance:** capacity planning, load testing (k6/Locust/JMeter), benchmarking, autoscaling, the USE method for saturation.
- **Incident management:** severity levels, on-call, incident commander / **Incident Command System** roles, runbooks, war room, comms, MTTR/MTTD/MTBF, **blameless postmortems** (timeline, root cause, action items), 5 Whys.
- **Production debugging methodology:** observe→hypothesize→test→narrow→fix→verify→document; correlation vs causation; recent-change-first; bisect.
- 🧪 Labs: add retry+circuit breaker+timeout to a client; run a load test and find the breaking point; write a postmortem for an induced incident; design SLOs for your capstone service.
- 🎯 SLO vs SLA; error budget meaning; circuit breaker vs retry; how to handle a cascading failure; walk a postmortem; RPO vs RTO; multi-AZ vs multi-region.

---

## 9. AI / ML PLATFORM (MLOps / AIOps / LLMOps) — the band differentiator

> You don't need to be a research scientist. You need to **build and run the infrastructure that trains, serves, monitors, fine-tunes, and orchestrates models** — and explain the ML concepts well enough to operate them.

### M19 — ML & Deep Learning Fundamentals for Infra Engineers 🔴
> "Operate, not author" — but you'll be asked basic ML on MLOps/AI rounds ("explain overfitting & how you'd prevent it", "precision vs recall for fraud", "how do you handle class imbalance", "what is data leakage"). Know these cold; you don't need the math derivations.
- **What ML is:** supervised vs unsupervised vs **self-supervised** vs reinforcement; classification vs regression vs ranking vs clustering; **generative vs discriminative**; parametric vs non-parametric; training vs inference; features/labels; **dataset split (train/val/test)**, holdout, **cross-validation** (k-fold, stratified), data splits leaking time (use temporal split for time series).
- **The two failure modes & the bias–variance tradeoff:** **underfitting** (high bias) vs **overfitting** (high variance), how to diagnose (train vs val gap, learning curves), capacity vs data.
- **Regularization (overfitting cures — commonly asked):** L1/L2 (Lasso/Ridge, weight decay), **dropout**, **batch/layer normalization**, **early stopping**, **data augmentation**, ensembling/bagging, more data, reducing capacity.
- **Optimization & training mechanics:** **loss functions** (MSE/MAE for regression, **cross-entropy** + **softmax** for classification, contrastive/triplet for embeddings), **gradient descent** (batch/SGD/mini-batch), optimizers (SGD+momentum, **Adam/AdamW**), **learning rate** + schedules (warmup, cosine/step decay), epochs/batch size, **backprop** (conceptual chain rule), **vanishing/exploding gradients**, gradient clipping, **activation functions** (ReLU/GELU/sigmoid/tanh/softmax).
- **Data problems (MLOps-critical):** **data leakage** (train/test contamination, target leakage, look-ahead), **class imbalance** (resampling/SMOTE, class weights, threshold tuning, PR-AUC over ROC-AUC), label noise & labeling quality, sampling/selection bias, missing data/imputation, feature scaling/normalization/encoding, outliers, distribution shift (train vs serve).
- **Evaluation depth:** **confusion matrix**, **precision/recall/F1** and the **precision–recall tradeoff** + threshold selection, **ROC-AUC vs PR-AUC** (use PR-AUC when imbalanced), accuracy's trap on imbalance, regression metrics (RMSE/MAE/R²), ranking metrics (nDCG/MAP/MRR), **calibration**, top-k accuracy, perplexity (LMs); offline vs **online eval** (A/B), business-metric alignment.
- **Classical ML algorithms (know one-line intuition + when to use each):** **linear regression**, **logistic regression** (+ regularized variants), **k-nearest neighbors (KNN)**, **naive Bayes**, **SVM** (kernels, margin), **decision trees** (splitting, overfitting), **ensembles** — **random forest** (bagging) and **gradient boosting** (**XGBoost/LightGBM/CatBoost**, the go-to for tabular), **k-means**/clustering, **PCA**/dimensionality reduction, **recommenders** (collaborative filtering, matrix factorization, content-based). When to pick classical/tabular ML over deep learning (small/tabular data → boosting usually wins).
- **Neural nets (conceptual):** neurons/layers/weights/biases, forward & backward pass, **CNNs** (vision, convolution/pooling), **RNN/LSTM/GRU** (sequence) and why they were superseded, **Transformers** (self-attention, **multi-head attention**, **positional encoding**, query/key/value, **softmax** attention, residual + layernorm, **encoder-only (BERT) vs decoder-only (GPT) vs encoder–decoder (T5)**, why they won — parallelism + long-range deps), **embeddings** (dense vector representations, similarity).
- **LLM-specific basics (bridge to M21/M23):** pretraining vs fine-tuning vs in-context learning, tokens/tokenization (BPE), context window, parameters vs **MoE** (activated params), scaling laws (intuition), temperature/top-p sampling, hallucination (why LLMs hallucinate).
- **Frameworks (operate, not author):** **PyTorch** (tensors, autograd, nn.Module, training loop, DataLoader, `.to(device)`, checkpoints, `state_dict`, TorchScript, `torch.compile`), **TensorFlow/Keras** (graph vs eager, SavedModel), **Hugging Face** (transformers, datasets, tokenizers, `pipeline`, `AutoModel`/`AutoTokenizer`, Trainer, the Hub), **scikit-learn** (classic ML, pipelines), **ONNX** (interchange/optimization).
- **Hardware & numerics:** CPU vs **GPU** vs TPU; why GPUs (parallel matmul); VRAM; CUDA/cuDNN; **precision** (fp32/tf32/fp16/bf16/fp8/int8), mixed precision; **model size vs memory math** (params × bytes; + optimizer states + gradients + activations for training — cross-ref M23).
- 🎯 explain overfitting & 3 ways to prevent it; precision vs recall (and which matters for fraud/medical); how to handle class imbalance; what is data leakage & how you catch it; ROC-AUC vs PR-AUC; what self-attention does; encoder vs decoder models; bias–variance; why GPUs for ML; what's an embedding; cross-entropy vs MSE.

### M20 — MLOps 🔴
- **ML lifecycle:** problem→data→features→train→evaluate→deploy→monitor→retrain; differences from software CI/CD (data + model + code three axes).
- **MLOps maturity (interview framing):** Google's **Level 0** (manual), **Level 1** (ML pipeline automation + CT), **Level 2** (full CI/CD/CT automation); Microsoft maturity model; where an org sits and how to level it up. The three pipelines: **data pipeline, training/CT pipeline, serving pipeline**.
- **Reproducibility & versioning (the four things to version):** code, **data**, **model**, and **config/environment**; deterministic training (seeds), pinned deps, containerized training, artifact lineage end-to-end.
- **Data:** data pipelines/ETL/ELT, data validation (Great Expectations), feature engineering, **feature stores** (Feast — online vs offline, point-in-time correctness), data versioning (**DVC**, LakeFS), data lineage.
- **Experiment tracking & registry:** **MLflow** (tracking, projects, models, registry), **Weights & Biases**, params/metrics/artifacts, reproducibility, model registry (staging/production/archived, model lineage, approval).
- **Pipelines/orchestration:** **Kubeflow Pipelines**, **Airflow**, **Argo Workflows**, Metaflow, Prefect, Dagster; DAGs, scheduling, retries, parameterization, caching.
- **Training infra:** distributed training (data vs model vs pipeline parallelism, DDP, DeepSpeed/FSDP, Horovod), checkpointing, spot/preemptible training, gang scheduling (Volcano), job queues, GPU sharing.
- **Model serving / deployment:** **KServe** (InferenceService, predictor/transformer/explainer, autoscale-to-zero), **Triton Inference Server** (multi-framework, dynamic batching, model ensemble, concurrent model execution), **TorchServe**, **TF Serving, Seldon Core, BentoML, Ray Serve**; online vs batch inference; **dynamic batching**; A/B testing, **canary/shadow deployment** for models; model-as-API (FastAPI wrapper); serverless inference.
- **CI/CD for ML (CT — continuous training):** automated retraining triggers, model tests (data tests, model validation, behavioral tests), pipeline promotion, rollback of models.
- **ML monitoring:** **data drift, concept drift, prediction drift**, feature skew (train/serve), model performance decay, ground-truth lag, Evidently/Arize/WhyLabs, outlier/anomaly detection, monitoring latency/throughput/cost alongside accuracy.
- **Governance & Responsible AI:** model cards & datasheets, reproducibility, audit trails, lineage, **explainability** (SHAP, LIME, feature importance, attention viz), **fairness/bias** (group fairness metrics, disparate impact, mitigation), privacy (PII, differential privacy awareness, GDPR "right to explanation"), model risk management, approval gates, the EU AI Act / regulatory awareness, human-in-the-loop for high-stakes decisions.
- 🧪 Labs: track + register a sklearn/torch model in MLflow; serve it via KServe or BentoML; build a Kubeflow/Argo pipeline (data→train→eval→register); add a drift monitor with Evidently.
- 🎯 MLOps vs DevOps; train/serve skew; data vs concept drift; how you'd roll back a bad model; what a feature store solves; batch vs online inference; how to CI/CD a model.

### M21 — LLMOps & RAG 🔴
- **LLM fundamentals for ops:** tokens/tokenization (BPE), context window, parameters vs activated params (MoE), **KV cache**, temperature/top-p/top-k, max tokens, prompt vs completion, system/user/assistant roles, function/tool calling, structured outputs (JSON mode), streaming.
- **LLM serving infra:** **vLLM** (PagedAttention, continuous batching, high throughput), **TGI** (Text Generation Inference), TensorRT-LLM, llama.cpp/Ollama (local/GGUF), **dynamic/continuous batching**, KV-cache management, **quantized serving** (cross-ref M23), speculative decoding, multi-GPU (tensor/pipeline parallel), prompt caching, request routing/load balancing across replicas, scale-to-zero (KEDA), GPU autoscaling.
- **Prompt engineering & management:** zero/few-shot, chain-of-thought, ReAct, prompt templates, **prompt versioning** & registries, system prompts, guardrails/jailbreak resistance.
- **RAG (Retrieval-Augmented Generation) — drill every step:**
  - Ingestion: document loading, **chunking** (fixed, recursive, semantic, by structure; overlap; chunk-size tradeoffs), metadata extraction.
  - **Embeddings:** embedding models (OpenAI, BGE, E5, sentence-transformers), dimensions, normalization.
  - **Vector store** (cross-ref M17.4): indexing, ANN, metadata filters.
  - **Retrieval:** top-k, similarity threshold, **hybrid search** (dense + BM25/sparse), **re-ranking** (cross-encoders, Cohere rerank), MMR (diversity), query transformation/expansion, HyDE, multi-query, parent-document/small-to-big.
  - Generation: context injection, prompt assembly, citation, context-window budgeting, lost-in-the-middle.
  - Advanced: GraphRAG, agentic RAG, contextual retrieval, caching.
- **Evaluation (LLM-specific, hard & important):** **LLM-as-a-judge**, **Ragas** (faithfulness, answer/context relevance, context precision/recall), groundedness/hallucination detection, golden datasets, regression eval in CI, human eval, A/B; latency/cost/quality tradeoffs.
- **Guardrails & safety:** input/output validation, PII redaction, toxicity/jailbreak filters (NeMo Guardrails, Guardrails AI, Llama Guard), rate limiting, prompt-injection defense, content moderation.
- **LLM observability & cost:** **Langfuse, Arize Phoenix, LangSmith, Helicone** — traces, token usage, **cost per request**, latency (TTFT, tokens/sec), spans across agent steps, eval scoring in prod; semantic caching (GPTCache).
- **LLMOps pipeline:** prompt CI/CD, eval gates, model/version routing, fallbacks, canary for prompts/models, feedback loops, fine-tune-vs-RAG-vs-prompt decision.
- **MLOps vs LLMOps (interview classic):** MLOps = tabular/deterministic metrics/feature drift/own-model training; LLMOps = unstructured text, probabilistic outputs, prompts, embeddings, semantic eval, hallucinations, multi-agent state, token cost, often using foundation models via API.
- 🧪 Labs: build a RAG over your notes (pgvector + embeddings + an LLM) with hybrid search + reranking; add Ragas eval + a Langfuse trace; serve a small model with vLLM and measure tokens/sec; add a guardrail.
- 🎯 MLOps vs LLMOps; how you'd evaluate a RAG system; chunking & retrieval tuning; what KV cache / continuous batching do; fine-tune vs RAG vs prompt; how to control LLM cost in prod; hallucination mitigation.

### M22 — Agentic AI & Orchestration 🔴 (JD calls out ADK/LangChain/AutoGPT/CrewAI)
- **Agent fundamentals:** the agent loop (**reason → act → observe**, ReAct), **tool/function calling**, planning, reflection, memory (short-term/conversation, long-term/vector), state, **human-in-the-loop** checkpoints, autonomy levels, agent vs workflow vs chain.
- **Frameworks (know what each is for):**
  - **LangChain** — chains, tools, agents, memory, retrievers, LCEL; broad ecosystem.
  - **LangGraph** — graph/state-machine agents (nodes = steps/tools/decisions, edges, conditional routing, persistence/checkpointing, human-in-the-loop); the current standard for controllable agents.
  - **CrewAI** — role-based multi-agent crews (agents, tasks, processes, delegation).
  - **AutoGen** (Microsoft) — conversational multi-agent, group chat, code execution.
  - **AutoGPT** — early autonomous-agent pattern (goal → self-prompting loop).
  - **ADK (Agent Development Kit)** — Google's agent framework (agents, tools, sessions, deployment) / vendor agent SDKs; understand the pattern (agent + tools + orchestration + deployment).
  - **LlamaIndex** — data framework / agentic RAG; **Semantic Kernel** (awareness).
- **Multi-agent orchestration:** supervisor/router patterns, sequential vs hierarchical vs parallel, agent-to-agent handoff, shared state/memory, **structured boundaries & checkpoints** (why orchestration frameworks exist), evaluation of agent traces.
- **MCP (Model Context Protocol):** standard for tools/data sources to LLMs (servers, tools, resources); why it matters for interop.
- **Tooling reality:** **uv** as the package manager standard for agent frameworks; vector store + embeddings for memory; observability of multi-step agent runs (Langfuse/Phoenix traces).
- **Productionizing agents:** determinism/reliability problems, retries, timeouts, cost control (token budgets), guardrails, eval, caching, sandboxing tool/code execution, latency.
- 🧪 Labs: build a 2–3 tool agent in **LangGraph** (e.g., search + calculator + RAG) with a human-in-the-loop checkpoint; a small **CrewAI** crew (researcher + writer); trace it in Langfuse; expose one tool via MCP.
- 🎯 what is an agent / the ReAct loop; LangChain vs LangGraph vs CrewAI vs AutoGen; how to make agents reliable in prod; multi-agent orchestration patterns; what MCP solves; how to control agent cost.

### M23 — Fine-Tuning & Model Optimization 🔴 (JD: train/fine-tune LLMs, LoRA/QLoRA, quantization, pruning)
- **When to fine-tune:** prompt eng → RAG → fine-tune decision tree; cost/benefit; data requirements; risks (catastrophic forgetting, overfitting).
- **Training data:** instruction datasets, formatting (chat templates), data quality > quantity, synthetic data, train/val split, dedup.
- **Full fine-tuning vs PEFT:** why PEFT (memory/cost); freezing base weights.
- **PEFT methods (the JD list):**
  - **LoRA** — low-rank decomposition of weight updates (ΔW = B·A, rank r ≪ dims), only train small matrices, merge or keep as adapters; rank/alpha/target-modules hyperparams.
  - **QLoRA** — 4-bit (NF4) quantized frozen base + LoRA on top + double quantization + paged optimizers; fine-tune big models on one GPU.
  - **Adapters** (bottleneck layers), **Prefix tuning / P-tuning / Prompt tuning** (learnable soft prompts), IA³; the PEFT library (Hugging Face).
- **Alignment / preference tuning:** SFT (supervised fine-tune) → **RLHF** (reward model + PPO) → **DPO** (Direct Preference Optimization, simpler), ORPO/KTO (awareness); RLAIF.
- **Optimization & compression (for serving):**
  - **Quantization** — post-training (PTQ) vs quantization-aware training (QAT); formats/methods: **GPTQ, AWQ, GGUF, bitsandbytes (8/4-bit), INT8/FP8**; tradeoffs (size/speed vs accuracy).
  - **Pruning** — structured vs unstructured, magnitude pruning, sparsity.
  - **Knowledge distillation** — teacher→student, smaller models (SLMs).
  - Other serving optims: flash attention, KV-cache, continuous batching, speculative decoding, tensor parallelism (cross-ref M21).
- **Training infra for fine-tuning:** GPU memory math (model + optimizer states + gradients + activations), gradient checkpointing, mixed precision, **DeepSpeed/FSDP** (ZeRO stages), accelerate, multi-GPU/multi-node, spot training, checkpointing/resume, experiment tracking.
- **Tooling:** Hugging Face **transformers + peft + trl + bitsandbytes + accelerate**, Axolotl, Unsloth, Llama-Factory.
- 🧪 Labs (Colab/free GPU ok): **QLoRA fine-tune** a small model (e.g., a 1–3B) on a small instruction set with HF peft+trl; quantize a model to 4-bit GGUF and run via llama.cpp; measure size/latency before/after.
- 🎯 LoRA vs QLoRA (and the math intuition); fine-tune vs RAG vs prompt; PTQ vs QAT; what GGUF/AWQ/GPTQ are; RLHF vs DPO; how to fit a big model on one GPU; quantization accuracy tradeoff.

### M24 — GPU Infrastructure 🟡 (🔴 for MLOps/LLM serving roles)
- GPU basics: cores/SMs, VRAM, memory bandwidth, CUDA/cuDNN, NCCL (multi-GPU comm), NVLink, fp32/fp16/bf16/fp8/int8.
- **GPUs in Kubernetes:** NVIDIA **device plugin**, `nvidia.com/gpu` resource, GPU Operator, node labels/taints for GPU pools, **MIG** (Multi-Instance GPU partitioning), **time-slicing**, fractional GPU, gang scheduling.
- Cloud GPUs: instance types (A100/H100/L4/T4), spot GPUs, quotas, cost (GPUs are the budget), capacity reservations.
- Scheduling & utilization: bin-packing, GPU sharing, monitoring GPU util/memory (DCGM exporter → Prometheus), avoiding idle GPUs (the #1 cost issue), autoscaling GPU nodes (Karpenter/Cluster Autoscaler).
- Serving frameworks on GPU: Triton, vLLM, TensorRT-LLM (cross-ref M20/M21).
- 🎯 how to schedule GPUs in k8s; MIG vs time-slicing; how to cut GPU inference cost; how to monitor GPU utilization.

### M25 — AIOps 🟡
- **What AIOps is:** applying ML/AI to IT operations data (metrics/logs/traces/events) for detection, correlation, prediction, automation.
- **Capabilities:** **anomaly detection** (on metrics/logs — statistical + ML), **alert correlation & noise reduction** (grouping related alerts, deduplication, root-cause hints), **event/incident clustering**, **predictive** (capacity forecasting, failure prediction), **log analytics/pattern mining** (log clustering, drain), automated/auto-remediation (runbooks triggered by detection), change-impact analysis.
- **Where LLMs fit (modern AIOps):** summarizing incidents, RCA assistants, natural-language querying of telemetry, auto-generating postmortems, copilots for on-call.
- **Tooling/awareness:** Dynatrace Davis, Datadog Watchdog, Moogsoft, BigPanda, PagerDuty AIOps, Elastic ML, Prometheus + anomaly detectors.
- 🎯 what AIOps adds over normal monitoring; how anomaly detection on metrics works; alert-fatigue reduction; how would you use an LLM in incident response.

---

## 10. SYSTEM DESIGN (M26) 🔴

> In 2026 this matters **more than tool trivia**. Two flavors for this band: **infrastructure/platform design** and **ML/LLM system design**. Practice the framework out loud, recorded.

### 10.1 The framework (use every time)
1. **Clarify requirements** — functional (what it does) + **non-functional** (scale, latency, availability, consistency, cost, security). Ask, don't assume.
2. **Estimate** — users/QPS, read:write ratio, data size, bandwidth, storage growth, peak vs avg (back-of-envelope).
3. **API / interface** — define the contract.
4. **Data model** — entities, storage choice (SQL vs NoSQL vs object vs vector), schema.
5. **High-level design** — boxes & arrows: client → LB → service → cache → DB → queue → workers.
6. **Deep dive** — pick 1–2 components and go deep (the interviewer steers).
7. **Bottlenecks & scale** — identify single points of failure, hot spots; add caching, sharding, replication, async, CDN.
8. **Tradeoffs & justify** — CAP choice, consistency model, cost vs latency; state what you'd monitor and how it fails.

### 10.2 Building blocks to master
- Load balancing (L4/L7, algorithms, health), reverse proxy/API gateway, CDN.
- Caching (client/CDN/app/DB; cache-aside; invalidation; hot keys), Redis.
- Databases: replication, **sharding/partitioning** (range/hash/geo), indexing, read replicas, **CAP theorem**, consistency (strong/eventual), ACID vs BASE.
- Async & messaging: **queues** (SQS/RabbitMQ), **streams** (**Kafka**: topics/partitions/offsets/consumer groups), pub/sub, event-driven, idempotency, exactly-once vs at-least-once, DLQ, backpressure.
- Scaling: horizontal vs vertical, stateless services, autoscaling, partitioning, rate limiting, **circuit breaker/retry/timeout/bulkhead** (cross-ref M18).
- Storage: object (S3) vs block vs file; blob + metadata pattern.
- Consistency & coordination: leader election, consensus (Raft), distributed locks, sagas, 2PC.
- Observability & SLOs baked into the design.
- Multi-region, failover, DR (RPO/RTO).

### 10.3 Infra/platform design prompts (your band — practice these)
- Design a **multi-region Kubernetes platform** (clusters, networking, GitOps, secrets, ingress, DR).
- Design a **CI/CD platform** for 200 microservices (monorepo, caching, affected-builds, security gates).
- Design an **observability platform** (metrics+logs+traces at scale, cardinality, retention, cost).
- Design a **secrets management** system across many clusters.
- Design an **internal developer platform (IDP)** / self-service infra (golden paths, templates).
- Design a **container registry / artifact** system with scanning & signing.
- Design **autoscaling** for spiky workloads (HPA/KEDA/Karpenter, cost).
- Design a **log aggregation pipeline** (collect→buffer→index→query→retain).
- Design a **deployment system** with canary + automated rollback.

### 10.4 ML / LLM system design prompts
- Design an **ML training platform** (data→features→distributed training→registry→serving) on k8s with GPUs.
- Design a **model serving platform** (multi-model, autoscale-to-zero, canary, GPU sharing, latency SLO).
- Design a **feature store** (online/offline, freshness, point-in-time).
- Design a **RAG service at scale** (ingestion pipeline, vector DB sharding, retrieval+rerank, caching, eval, cost).
- Design an **LLM inference platform** (vLLM fleet, KV cache, batching, routing, autoscaling GPUs, cost/latency).
- Design a **multi-agent system** in production (orchestration, state, tools, guardrails, observability, cost control).
- Design an **ML monitoring/drift detection** system.
- Design a **fine-tuning pipeline** (data→QLoRA→eval→register→deploy).
- Classic ML-design: recommendation system, search/ranking, fraud detection, news feed.

### 10.5 Practice method
- 1 design/day in Week 3, **whiteboard + talk out loud, record, self-review** against the framework. Time-box 45 min. After, write the 3 tradeoffs you'd defend.

---

## 11. INTERVIEW QUESTION BANK (M27) 🎯

> Convert each into a flashcard. Answer out loud in ≤2 min. (Detailed Q&A also live in the three source roadmaps' "Interview Questions" subsections — mine those.)

### 11.1 Rapid-fire technical (be instant)
- Linux: SIGTERM vs SIGKILL; zombie process; load average meaning; what fills inodes; OOM killer.
- Net: TCP vs UDP; TLS handshake; DNS resolution path; SG vs NACL; URL-to-render; TIME_WAIT.
- Containers: container vs VM; CMD vs ENTRYPOINT; shrink an image; overlayfs; PID 1 problem.
- K8s: 4 Service types; Endpoints/EndpointSlices; how a request reaches a pod; liveness vs readiness vs startup; what's in etcd; Deployment vs StatefulSet; RBAC pieces; CrashLoopBackOff debug; HPA vs VPA vs CA vs Karpenter; how Secrets are stored.
- Terraform: state & locking; count vs for_each; drift; secrets in state; modules.
- CI/CD: blue-green vs canary vs rolling; monorepo pipeline; OIDC vs keys; SAST/DAST/SCA.
- GitOps: vs push CD; ArgoCD drift/heal; Helm vs Kustomize.
- AWS: IAM role vs user vs policy; IRSA; S3 storage classes/consistency; NAT GW cost; Multi-AZ vs replica.
- Observability: counter vs gauge vs histogram; RED vs USE; what to alert on; SLO/error budget; cardinality.
- DB: ACID & isolation levels; index tradeoffs; SQL vs NoSQL; cache invalidation; embeddings & vector search; CAP.
- ML/LLM: training vs inference infra; data vs concept drift; MLOps vs LLMOps; RAG eval; LoRA vs QLoRA; fine-tune vs RAG vs prompt; quantization tradeoff; LangChain vs LangGraph vs CrewAI; agent reliability; GPU scheduling/cost.

### 11.2 Live troubleshooting (the newest round — narrate your thinking)
- "This container won't start" → events → logs → exec → config/secret → image → resources → node.
- "Pods pending" → describe → scheduling reasons (insufficient cpu/mem, taints, PVC unbound, affinity).
- "Service unreachable" → endpoints empty? → readiness? → selector mismatch? → NetworkPolicy? → DNS? → kube-proxy.
- "High latency in prod" → which layer? metrics → traces → DB/slow query → cache miss → GC → saturation.
- "Disk full on node" → du → logs/images → eviction → cleanup → prevention.
- "Terraform apply failing/drift" → state → plan → import/refresh → lock.
- "Pipeline suddenly slow" → caching → parallelism → runner saturation → affected builds.
- "GPU utilization low / cost high" → batching → autoscaling-to-zero → MIG/time-slicing → idle nodes.
- Always: state hypothesis → which command → what you expect → next branch. **Knowing which logs to check = passing.**

### 11.3 Behavioral (STAR) — prep 8–10 stories
- **STAR** = Situation, Task, Action, Result (quantify the result).
- Map stories to these themes (and to each JD bullet): an outage you caused/fixed; a hard debugging win; influencing a technical decision; disagreement with a teammate; a risky change done safely (risk & controls); learning something fast under pressure; reducing toil/cost; mentoring; missed deadline/failure & lesson; driving a migration/transformation.
- Have ready: "tell me about a k8s change that caused an outage" (extremely common), "a time you reduced cost," "a time you automated toil," "biggest production incident."
- Company/role fit: why this role, why this company, strengths/weaknesses, questions for them.

### 11.4 Domain deep-dive (be ready to go 20 min deep on YOUR area)
- Pick 2–3 from: Kubernetes internals, Terraform at scale, CI/CD platform, observability, LLM serving, fine-tuning, RAG. Know these cold, including war stories.

---

## 12. CAPSTONE PROJECTS (M28) 🏗️

> Projects prove you can *do the job* and feed your STAR stories + system-design answers. Build **2–3**, dockerized, on GitHub, with a README + architecture diagram + a 5-min demo video. Each maps to multiple modules.

1. **End-to-end GitOps platform (core DevOps).** Terraform → EKS/kind → ArgoCD → Helm app → GitHub Actions (build/scan/sign/push) → Prometheus+Grafana+Loki → HPA + NetworkPolicy + RBAC + External Secrets. *Covers M9–M16.*
2. **Kubernetes Operator / controller (Go or Python).** A CRD + reconcile loop that automates something real (e.g., auto-provision a namespace bundle, or a "ModelDeployment" CRD). *Covers M5-Go/Py, M11.*
3. **MLOps pipeline.** Data→train→eval→MLflow registry→KServe/BentoML serving→drift monitoring (Evidently)→retrain trigger, orchestrated by Argo/Kubeflow. *Covers M19–M20, M24.*
4. **LLM inference + RAG platform.** vLLM serving on GPU (or local) + RAG (pgvector, hybrid search, rerank) + Ragas eval + Langfuse observability + cost dashboard + guardrails. *Covers M21, M17.4.*
5. **Agentic app.** LangGraph multi-tool agent (with RAG tool) + human-in-the-loop + tracing + an MCP-exposed tool; optional CrewAI variant. *Covers M22.*
6. **Fine-tuning project.** QLoRA fine-tune a small model on a custom dataset + quantize to GGUF + before/after eval + serve. *Covers M23.*
7. **DevOps automation tooling.** A Go/Python CLI: audits clusters/AWS for misconfig & cost, outputs a report. *Covers M5, M9, M16.*

> Minimum viable for the sprint: do **#1** fully, plus **one** of #4/#5/#6 to show the AI side. That combination covers the entire JD.

---

## 13. RESOURCES (curated, don't drown)
- **Docs first (primary truth):** Kubernetes, Terraform, AWS, Prometheus, Hugging Face, LangGraph/LangChain, vLLM, ArgoCD docs.
- **Practice:** kind/minikube locally; LocalStack for AWS; killercoda/play-with-k8s; LeetCode (DSA); Google Colab (GPU for fine-tuning).
- **Certs (optional signal, not required):** CKA (k8s), AWS SAA/DevOps Pro, Terraform Associate.
- **Interview prep:** the three source roadmaps' Interview/System-Design sections; "Designing Data-Intensive Applications" (skim for system design); awesome-mlops / awesome-llmops lists.
- The original detailed roadmaps remain your **deep reference** — this file is the index + prioritizer over them.

---

## 14. THE 14-DAY COMPRESSED VARIANT (if you truly have only 2 weeks)
- **Still do Phase 0 first** (Python basics + Big-O + Go basics) — compress to 1–2 days/evenings if you already code; it's the floor everything else stands on. Don't skip complexity.
- **D1** Linux+Bash+Net (M1/M2/M4 🔴 only). **D2** Git+Docker (M3/M10). **D3** K8s core I (M11). **D4** K8s core II + debug (M11). **D5** Terraform + AWS core (M12/M9). **D6** CI/CD + GitOps (M13/M14). **D7** REVIEW + Mock #1.
- **D8** Python platform (M5-Py). **D9** Observability + Security (M15/M16). **D10** MLOps + serving (M20). **D11** LLMOps + RAG (M21). **D12** Agentic + Fine-tuning headlines (M22/M23). **D13** System design + DSA blitz (M26/M6). **D14** FULL MOCK + cheat-sheet + spaced-recall.
- Go = read-only (M5-Go 🔴 lines). DSA = 1/day. Skip 🟢 entirely. Build capstone #1 only.

---

## 15. (reserved)

## 16. RETENTION SYSTEM — TRACKERS & CHEAT-SHEET ("learn once, never forget")

### 16.1 Spaced-repetition tracker (fill the dates; review = active recall, not re-read)
> When you "learn" a module, put today's date in **Learned**, then compute the 6 review dates (+0 same day, +1, +3, +7, +16, +35). Tick each when done. If you fail a recall, reset that module's clock to "+1" again.

| Module | Learned | R1 (+0) | R2 (+1) | R3 (+3) | R4 (+7) | R5 (+16) | R6 (+35) | Confidence 🔴🟡🟢 |
|---|---|---|---|---|---|---|---|---|
| M1 Linux | | | | | | | | |
| M2 Networking | | | | | | | | |
| M3 Git | | | | | | | | |
| M4 Bash | | | | | | | | |
| M5-Py Python | | | | | | | | |
| M5-Go Go | | | | | | | | |
| M6 DSA | | | | | | | | |
| M9 AWS | | | | | | | | |
| M10 Docker | | | | | | | | |
| M11 Kubernetes | | | | | | | | |
| M12 Terraform | | | | | | | | |
| M13 CI/CD | | | | | | | | |
| M14 GitOps/Helm/ArgoCD | | | | | | | | |
| M14b Service Mesh | | | | | | | | |
| M15 Observability | | | | | | | | |
| M16 Security | | | | | | | | |
| M17 Databases | | | | | | | | |
| M18 SRE | | | | | | | | |
| M19 ML fundamentals | | | | | | | | |
| M20 MLOps | | | | | | | | |
| M21 LLMOps/RAG | | | | | | | | |
| M22 Agentic AI | | | | | | | | |
| M23 Fine-tuning/Opt | | | | | | | | |
| M24 GPU infra | | | | | | | | |
| M25 AIOps | | | | | | | | |
| M26 System design | | | | | | | | |

### 16.2 Daily "blurt sheet" ritual (the core retention act)
For each module due today: on a blank page, write **everything you remember** in 5 minutes (the sub-topic headers from the catalog). Then open this file and mark gaps in red. Those red gaps are tomorrow's flashcards. This single habit is what converts "studied" into "never forget."

### 16.3 Pre-interview cheat-sheet (build your own, night before — keep to 1 page)
Skim the relevant module's 🎯 line + sub-topic list as a **checklist** and jot one-liners for:
- The 4 K8s Service types + how a request reaches a pod.
- Liveness vs readiness vs startup; CrashLoopBackOff debug steps.
- Terraform state/locking; count vs for_each.
- SG vs NACL; IAM role vs policy; IRSA.
- Blue-green vs canary vs rolling; OIDC vs keys.
- RED vs USE; counter/gauge/histogram; SLO/error budget.
- ACID/isolation; SQL vs NoSQL; embeddings + vector search.
- MLOps vs LLMOps; RAG pipeline + eval; LoRA vs QLoRA; fine-tune vs RAG vs prompt.
- LangChain vs LangGraph vs CrewAI; agent reliability; MCP.
- Your 3 strongest deep-dive topics + 8 STAR stories (one line each).
- The system-design framework (8 steps).

### 16.4 Weekly self-audit (every Sunday)
- Which 🔴 items can I explain out loud in 2 min without notes? (those are "done")
- Which modules slipped on the SR tracker? (catch them up first)
- Did I do ≥1 lab, ≥1 system design, ≥1 mock, ≥10 DSA this week?
- Promote one 🟡 area to 🔴 mastery next week.

---

## 17. FINAL NOTES
- **Breadth + selective depth wins.** Cover every 🔴 sub-topic shallowly enough to discuss; go genuinely deep on your capstones and 2–3 chosen areas.
- **Doing > reading.** Every module has a 🧪 lab — the lab is the learning; the bullets are the checklist.
- **Narrate everything out loud.** Coding, design, troubleshooting, behavioral — the interview tests your *narration* as much as your knowledge.
- **The retention engine is non-optional.** Active recall + spaced repetition + teaching is the only thing that makes "learn once, never forget" real. Run Section 16 daily.
- This file is the **map**; the three source roadmaps are the **territory** (deep explanations, code, more interview Q&A). Use this to prioritize and audit; dive into them for depth.

<!-- END OF ROADMAP -->








