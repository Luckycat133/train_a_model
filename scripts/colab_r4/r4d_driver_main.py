import math
import hashlib
import argparse, fcntl, json, os, shutil, signal, subprocess, sys, time
from datetime import timezone
UTC = timezone.utc
from pathlib import Path
from scripts.colab_r4.r4d_driver_phases import run_selected_arm_continuation
from scripts.colab_r4.r4d_panel_checks import apply_fragment_patch, check_common_validation, check_resumed_baseline, check_same_cloud_point, check_worker_exit, checked_restore_record, extract, full_validation, interval_rate, pilot_ok, quality_observation, sha, single_artifact, stream_lines, trim_cache, utc_now, verify_remote, write

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", type=Path, required=True)
    ap.add_argument(
        "--root", type=Path, default=Path("/content/classical-clean-r4b-20261212")
    )
    ap.add_argument("--parent-folder-id", required=True)
    ap.add_argument("--deployment-sha256", required=True)
    a = ap.parse_args()
    if not a.parent_folder_id or sha(a.deployment) != a.deployment_sha256:
        raise ValueError("Missing parent or untrusted deployment manifest")
    if not __debug__:
        raise RuntimeError("Do not disable runtime contract checks")
    d = json.loads(a.deployment.read_text())
    revision = d["source_revision"]
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(c not in "0123456789abcdef" for c in revision)
    ):
        raise ValueError("Expected pinned Git commit")
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "driver.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # A new PID is not proof that a prior training process stopped.
    active = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes()
        except OSError:
            continue
        if any(
            x in cmd
            for x in [b"continue_classical.py", b"verify_classical_stage_live.py"]
        ):
            active.append(
                {"pid": int(p.parent.name), "command": cmd.decode(errors="replace")}
            )
    if active:
        raise RuntimeError(
            "Inspect existing workers; duplicate dispatch refused: "
            + json.dumps(active)
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Free GPU unavailable; no large-model CPU fallback")
    if str(torch.__version__) != "2.14.1+cu130":
        raise RuntimeError("Runtime changed; validate a new runtime identity first")
    repo = root / "source"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/Luckycat133/train_a_model.git",
                str(repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "sparse-checkout", "init", "--no-cone"], cwd=repo, check=True
        )
        subprocess.run(
            ["git", "sparse-checkout", "set", "--no-cone", "--stdin"],
            input="/src/\n/scripts/\n/tests/\n/requirements-corpus.txt\n/requirements-drive.txt\n/AGENTS.md\n/README.md\n/LICENSE\n",
            text=True,
            cwd=repo,
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--detach", d["source_revision"]], cwd=repo, check=True
        )
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != d["source_revision"]
    ):
        raise RuntimeError("source revision mismatch")
    for name, h in d["source_files"].items():
        if sha(repo / name) != h:
            raise RuntimeError("source hash mismatch: " + name)
    sys.path.insert(0, str(repo / "scripts"))
    sys.path.insert(0, str(repo))
    from classical_runtime_policy import configure_runtime_policy

    runtime = configure_runtime_policy("cuda")
    gpu_observed = {
        "observed_at": utc_now(),
        "device": torch.cuda.get_device_name(),
        "kind": "existing_or_new_runtime_observed",
        "allocation_time_known": False,
    }
    if runtime["device_capability"] != [7, 5]:
        raise RuntimeError(
            "Expected free T4; inspect actual device before changing plan"
        )
    import google.auth
    from drive_checkpointing import DriveCheckpointStore, build_drive_service
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

    creds, _ = google.auth.default()
    api = build_drive_service(creds)
    prior = DriveCheckpointStore(
        api, a.parent_folder_id, d["parent"]["run_id"], root / "parent-discovery"
    ).latest_verified(d["parent"]["fingerprint"])
    if (
        prior is None
        or prior["updates"] != d["parent"]["updates"]
        or prior["sha256"] != d["parent"]["sha256"]
    ):
        raise RuntimeError(
            "Parent cloud state changed or is unresolved; reconcile latest weights and rebind plan before migration"
        )

    def download(file_id, path, h):
        path = Path(path)
        if path.exists():
            if sha(path) != h:
                raise RuntimeError("existing download differs: " + str(path))
            return path
        tmp = path.with_suffix(path.suffix + ".partial")
        with tmp.open("wb") as stream:
            dl = MediaIoBaseDownload(
                stream, api.files().get_media(fileId=file_id), chunksize=64 << 20
            )
            done = False
            while not done:
                _, done = dl.next_chunk(num_retries=3)
        if sha(tmp) != h:
            raise RuntimeError("download hash mismatch")
        os.replace(tmp, path)
        return path

    def publish(path, name):
        path = Path(path)
        payload = path.read_bytes()
        snapshot = root / (
            "upload-" + hashlib.sha256(name.encode()).hexdigest() + ".snapshot"
        )
        snapshot.write_bytes(payload)
        md5 = hashlib.md5(payload).hexdigest()
        size = len(payload)
        q = (
            "'"
            + d["folder_id"]
            + "' in parents and trashed=false and name='"
            + name.replace("'", "\\'")
            + "'"
        )
        found = (
            api.files()
            .list(q=q, fields="files(id),nextPageToken,incompleteSearch", pageSize=100)
            .execute(num_retries=3)
        )
        existing = single_artifact(found, name)
        media = MediaFileUpload(str(snapshot), resumable=True, chunksize=8 << 20)
        if existing:
            req = api.files().update(
                fileId=existing["id"],
                media_body=media,
                fields="id,size,md5Checksum",
            )
        else:
            req = api.files().create(
                body={"name": name, "parents": [d["folder_id"]]},
                media_body=media,
                fields="id,size,md5Checksum",
            )
        result = None
        while result is None:
            _, result = req.next_chunk(num_retries=3)
        meta = (
            api.files()
            .get(fileId=result["id"], fields="id,size,md5Checksum,parents")
            .execute(num_retries=3)
        )
        if (
            int(meta["size"]) != size
            or meta["md5Checksum"] != md5
            or meta["parents"] != [d["folder_id"]]
        ):
            raise RuntimeError("driver artifact upload verification failed")
        snapshot.unlink()
        return {
            "file_id": meta["id"],
            "bytes": size,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "md5": md5,
            "server_size_md5_parent_verified": True,
        }

    def read_meta(file_id):
        return (
            api.files()
            .get(
                fileId=file_id,
                fields="id,name,parents,size,md5Checksum,sha256Checksum,appProperties,trashed",
            )
            .execute(num_retries=3)
        )

    if shutil.disk_usage(root).free < 8 * 2**30:
        raise RuntimeError(
            "Insufficient temporary space for staging; preserve cloud points"
        )
    parts = [
        download(x["drive_id"], root / x["file"], x["sha256"])
        for x in d["data_archive"]["parts"]
    ]
    archive = root / "training-data.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".assembling")
        with tmp.open("wb") as dst:
            for p in parts:
                with p.open("rb") as src:
                    shutil.copyfileobj(src, dst)
        if sha(tmp) != d["data_archive"]["sha256"]:
            raise RuntimeError("assembled data hash mismatch")
        os.replace(tmp, archive)
    if sha(archive) != d["data_archive"]["sha256"]:
        raise RuntimeError("data archive mismatch")
    data = root / "data"
    restored = data / "archive-restored.json"
    was_restored = restored.exists()
    if was_restored:
        if (
            json.loads(restored.read_text()).get("patch_sha256")
            != d["fragment_patch"]["sha256"]
            or json.loads(restored.read_text())["archive_sha256"]
            != d["data_archive"]["sha256"]
        ):
            raise RuntimeError("existing data belongs to another deployment")
    else:
        patch = d["fragment_patch"]
        local_patch = download(patch["drive_id"], root / patch["file"], patch["sha256"])
        extract(archive, data)
        apply_fragment_patch(data, local_patch, d)
    for name, h in d["data_files"].items():
        # GPU gate evidence is deliberately added only by actual CUDA proof; runner
        # validates every evidence file/hash and its stage fingerprint on full runs.
        if was_restored and name.endswith("/training_approval.json"):
            continue
        if sha(data / name) != h:
            raise RuntimeError("packed/control artifact mismatch: " + name)
    if not was_restored:
        write(
            restored,
            {
                "patch_sha256": d["fragment_patch"]["sha256"],
                "archive_sha256": d["data_archive"]["sha256"],
            },
        )
    parent = download(
        d["parent"]["drive_file_id"], root / "parent7004.pt", d["parent"]["sha256"]
    )
    import continue_classical as runner

    state = {
        "gpu_observed": gpu_observed,
        "driver_sha256": sha(__file__),
        "state": "prepared",
        "pid": os.getpid(),
        "source_revision": d["source_revision"],
        "deployment_sha256": sha(a.deployment),
        "runtime": runtime,
        "quality_passed": False,
        "arms": {},
    }
    status = root / "driver-status.json"

    def report():
        state["reported_at"] = utc_now()
        write(status, state)
        publish(status, "driver-status.json")

    report()

    def run_worker(name, command):
        minimum = (
            15
            if name.endswith("-proof")
            else 10
            if name.endswith("-continuation")
            else 6
        )
        if shutil.disk_usage(root).free < minimum * 2**30:
            raise RuntimeError("insufficient local space for " + name)
        history = []
        start_step = 0
        previous_step = start_step if name.endswith("-continuation") else 0
        expected = None
        if not name.endswith("-proof") and hasattr(runner, "resume_pin"):
            expected = state["arms"][name.split("-")[0]]["cloud_checkpoint"]
            command = [*command, "--expected-cloud-point", runner.resume_pin(expected)]
        path = root / (name + ".log")
        out = command[command.index("--out") + 1]
        with path.open("a", buffering=1) as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            lines = stream_lines(process.stdout)
            prev = None
            prev_panel = None
            downloaded_path = last_metric = None
            baseline_seen = False
            try:
                state.pop("worker_exit", None)
                state.pop("last_rate", None)
                state.pop("worker_restore", None)
                state.update(
                    state="running",
                    worker_pid=process.pid,
                    worker_command=command,
                    worker_name=name,
                )
                report()
                for line in lines:
                    log.write(line)
                    print(line, end="", flush=True)
                    if line.startswith(
                        "DRIVE_CHECKPOINT_RESTORED "
                    ) and not name.endswith("-proof"):
                        if expected is None or "worker_restore" in state:
                            raise ValueError(
                                "unexpected or duplicate Drive restore event"
                            )
                        restored = json.loads(line.split(" ", 1)[1])
                        path_restore = checked_restore_record(
                            out, restored, expected, read_meta
                        )
                        downloaded_path = restored["downloaded_path"]
                        archive = publish(path_restore, name + "-" + path_restore.name)
                        state["worker_restore"] = {
                            "updates": restored["updates"],
                            "source_file_id": restored["file_id"],
                            "source_sha256": restored["sha256"],
                            "receipt": archive,
                            "rejected_count": len(restored.get("rejected", [])),
                        }
                        report()
                    if line.startswith("METRIC ") and not name.endswith("-proof"):
                        if expected is not None and "worker_restore" not in state:
                            raise ValueError(
                                "missing Drive restore receipt before first metric"
                            )
                        last_metric = metric = json.loads(line.split(" ", 1)[1])
                        if expected is not None and not baseline_seen:
                            check_resumed_baseline(metric, expected)
                            baseline_seen = True
                            state["worker_restore"]["baseline_verified"] = True
                            report()
                        current = name.split("-")[0]
                        arm_state = state["arms"][current]
                        panel = quality_observation(
                            metric, arm_state["fingerprint"], previous=prev_panel
                        )
                        if "train_nll" in metric:
                            rate = interval_rate(prev, metric)
                            prev = metric
                            if rate:
                                state["last_rate"] = dict(
                                    rate,
                                    worker=name,
                                    peak_allocated_gib=metric.get("peak_allocated_gib"),
                                )
                        if panel:
                            prev_panel = panel
                            panel.update(
                                observed_at=utc_now(),
                                worker=name,
                                last_rate=state.get("last_rate"),
                                last_reported_cloud_step=arm_state["cloud_checkpoint"][
                                    "updates"
                                ],
                            )
                            path_panel = root / (
                                name + "-samples-" + str(metric["updates"]) + ".json"
                            )
                            write(path_panel, panel)
                            arm_state["last_panel"] = dict(
                                publish(path_panel, path_panel.name),
                                updates=metric["updates"],
                                health=panel["health"],
                                flagged_prompts=panel["flagged_prompts"],
                                consecutive_prompts=panel["consecutive_prompts"],
                                review_required=panel["review_required"],
                            )
                            report()
                    if line.startswith("DRIVE_CHECKPOINT_VERIFIED "):
                        if expected is not None and not baseline_seen:
                            raise ValueError("cloud commit before verified restore baseline")
                        r = json.loads(line.split(" ", 1)[1])
                        current = name.split("-")[0]
                        if (
                            r["fingerprint"] != state["arms"][current]["fingerprint"]
                            or r["folder_id"] != d["arm_folders"][current]
                            or r["run_id"] != state["arms"][current]["run_id"]
                            or not r["complete"]
                        ):
                            raise ValueError("unexpected checkpoint identity")
                        state["checkpoint_observed_at"] = utc_now()
                        state["last_cloud_checkpoint"] = r
                        state["arms"][current]["cloud_checkpoint"] = r
                        report()
                        if name.endswith("-continuation"):
                            history.append(r)
                            trim_cache(Path(out), history, read_meta)
                            if (
                                r["updates"] // 1000 > previous_step // 1000
                                or r["updates"] == 1000
                            ):
                                point = (
                                    Path(out)
                                    / f"checkpoint_step_{r['updates']:06d}_attempt_{r['attempts']:06d}.pt"
                                )
                                # checkpoint_guard announces before the trainer renames the temporary file.
                                deadline = time.monotonic() + 30
                                while (
                                    not point.exists()
                                    and process.poll() is None
                                    and time.monotonic() < deadline
                                ):
                                    time.sleep(0.2)
                                if (
                                    not point.is_file()
                                    or point.is_symlink()
                                    or point.name != r["name"]
                                ):
                                    raise ValueError(
                                        "missing committed validation point"
                                    )
                                verify_remote(r, read_meta)
                                if torch.cuda.mem_get_info()[0] >= 3 * 2**30:
                                    try:
                                        val = full_validation(
                                            point, r, data, current, d, runtime
                                        )
                                        vp = root / (
                                            current
                                            + "-validation-"
                                            + str(r["updates"])
                                            + ".json"
                                        )
                                        write(vp, val)
                                        state["last_validation"] = publish(vp, vp.name)
                                        state["last_validation"]["splits"] = val[
                                            "splits"
                                        ]
                                        state["last_validation"]["updates"] = r[
                                            "updates"
                                        ]
                                        if (
                                            val["splits"]["old"]["nll"]
                                            > math.log(49.01814) + 0.1
                                            or val["splits"]["new"]["nll"]
                                            > math.log(254.73106) + 0.05
                                        ):
                                            state["validation_guard_stop"] = r[
                                                "updates"
                                            ]
                                            if process.poll() is None:
                                                process.terminate()
                                    except torch.cuda.OutOfMemoryError:
                                        state["validation_deferred_for_memory"] = r[
                                            "updates"
                                        ]
                                    finally:
                                        torch.cuda.empty_cache()
                                else:
                                    state["validation_deferred_for_memory"] = r[
                                        "updates"
                                    ]
                                report()
                            previous_step = r["updates"]
                        # Small current logs are supplementary; model persistence belongs to the synchronous store barrier.
                        for p in [
                            Path(out) / "status.json",
                            Path(out) / "metrics.jsonl",
                        ]:
                            if p.is_file():
                                publish(p, name + "-" + p.name)
            except BaseException:
                # An observer failure must not leave an untracked training worker running.
                # Only children of this exact Popen are eligible; request the trainer's
                # graceful checkpoint path and drain stdout while it saves and exits.
                children = (
                    Path("/proc")
                    / str(process.pid)
                    / "task"
                    / str(process.pid)
                    / "children"
                )
                if children.exists():
                    for pid in children.read_text().split():
                        cmd = Path("/proc") / pid / "cmdline"
                        if (
                            cmd.exists()
                            and b"continue_classical.py" in cmd.read_bytes()
                            and str(root).encode() in cmd.read_bytes()
                        ):
                            try:
                                os.kill(int(pid), signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                if process.poll() is None:
                    process.terminate()
                for line in lines:
                    log.write(line)
                process.wait()
                raise
            code = process.wait()
            state["worker_ended_at"] = utc_now()
            state.update(
                worker_exit=code, state="worker_failed" if code else "worker_finished"
            )
            publish(path, name + ".log")
            report()
            if code:
                raise RuntimeError("worker failed, inspect " + str(path))
            if not name.endswith("-proof"):
                for last in ("status.json", "metrics.jsonl"):
                    candidate = Path(out) / last
                    if candidate.is_file():
                        publish(candidate, name + "-" + last)
        result = (
            json.loads((Path(out) / "result.json").read_text())
            if (Path(out) / "result.json").exists()
            else None
        )
        if expected is not None:
            check_worker_exit(result, last_metric, downloaded_path, baseline_seen)
        return result

    results = {}
    budgets = {}
    plans = {}
    weights = {}
    for arm in ["shared", "isolated"]:
        packed = data / arm / "packed"
        planpath = data / arm / "stage-plan.json"
        plan = json.loads(planpath.read_text())
        out = root / arm
        if (
            plan.get("isolate_documents") is not (arm == "isolated")
            or plan["parent"] != d["parent"]
        ):
            raise ValueError("arm binding mismatch")
        plans[arm] = {
            k: v for k, v in plan.items() if k not in {"run_id", "isolate_documents"}
        }
        if plans["shared"] != plans[arm]:
            raise ValueError("arm plan mismatch")
        out.mkdir(parents=True, exist_ok=True)
        base = [
            sys.executable,
            str(repo / "scripts/continue_classical.py"),
            "--packed",
            str(packed),
            "--plan",
            str(planpath),
            "--parent-checkpoint",
            str(parent),
            "--device",
            "cuda",
            "--save-every",
            "100",
            "--save-seconds",
            "180",
            "--eval-every",
            "500",
            "--eval-batches",
            "8",
            "--generation-tokens",
            "120",
            "--out",
            str(out / "full"),
        ]
        probe = runner.parser().parse_args(base[2:] + ["--pilot-updates", "1"])
        _, config, fp, *_ = runner.prepare(probe)
        weights[arm] = float(config.get("repetition_weight", 0.0))
        store = DriveCheckpointStore(
            api, d["arm_folders"][arm], plan["run_id"], out / "discovery"
        )
        budgets[arm] = config["planned_updates"]
        proofpath = packed / "gpu_resume.json"
        if not proofpath.exists():
            q = (
                "'"
                + d["folder_id"]
                + "' in parents and trashed=false and name='"
                + arm
                + "-gpu-proof.json'"
            )
            cloud = (
                api.files()
                .list(
                    q=q,
                    fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                    pageSize=100,
                )
                .execute(num_retries=3)
            )
            f = single_artifact(cloud, arm + " GPU proof")
            if f:
                proof = download(
                    f["id"], out / "cloud-gpu-proof.json", f["sha256Checksum"]
                )
                reportvalue = json.loads(proof.read_text())
                if (
                    reportvalue["fingerprint"] != fp
                    or reportvalue["data_identity"] != plan["data_identity"]
                    or not reportvalue["complete_state_exactly_equal"]
                ):
                    raise RuntimeError("GPU proof belongs to different stage")
                approval = json.loads((packed / "training_approval.json").read_text())
                for gate in ["gpu_resume", "gpu_pilot"]:
                    p = packed / (gate + ".json")
                    write(p, reportvalue)
                    approval["gates"][gate] = True
                    approval["evidence"][gate] = {"file": p.name, "sha256": sha(p)}
                write(packed / "training_approval.json", approval)
            else:
                if store.latest_verified(fp) is not None:
                    raise RuntimeError(
                        "partial existing proof; reconcile its cloud points, do not dispatch a duplicate"
                    )
                command = [
                    sys.executable,
                    str(repo / "scripts/verify_classical_stage_live.py"),
                    "--repo",
                    str(repo),
                    "--packed",
                    str(packed),
                    "--plan",
                    str(planpath),
                    "--parent-checkpoint",
                    str(parent),
                    "--out",
                    str(out / "proof"),
                    "--folder-id",
                    d["arm_folders"][arm],
                ]
                run_worker(arm + "-proof", command)
                publish(out / "proof/proof.json", arm + "-gpu-proof.json")
        for gate in ["gpu_resume", "gpu_pilot", "cpu_resume"]:
            runner.checked_evidence(
                packed,
                json.loads((packed / "training_approval.json").read_text()),
                gate,
                fingerprint=fp,
                config=config,
            )
        latest = store.latest_verified(fp)
        if latest is None:
            raise RuntimeError("GPU gate has no complete checkpoint")
        state["arms"][arm] = {
            "run_id": plan["run_id"],
            "fingerprint": fp,
            "folder_id": d["arm_folders"][arm],
            "cloud_checkpoint": latest,
        }
        report()
        if latest["updates"] < 68:
            command = base.copy()
            ix = command.index("--parent-checkpoint")
            del command[ix : ix + 2]
            command = command + [
                "--pilot-updates",
                str(68 - latest["updates"]),
                "--folder-id",
                d["arm_folders"][arm],
                "--journal-dir",
                str(out / "upload-journal"),
            ]
            results[arm] = run_worker(arm + "-pilot", command)
            pilot_ok(results[arm], fp, plan, d["arm_folders"][arm], read_meta)
            if results[arm]["updates_this_run"] != 68 - latest["updates"]:
                raise ValueError("unexpected pilot progress")
            write(out / "pilot-result.json", results[arm])
            publish(out / "pilot-result.json", arm + "-pilot-result.json")
        else:
            q = (
                "'"
                + d["folder_id"]
                + "' in parents and trashed=false and name='"
                + arm
                + "-pilot-result.json'"
            )
            f = single_artifact(
                api.files()
                .list(
                    q=q,
                    fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                    pageSize=100,
                )
                .execute(num_retries=3),
                arm + " pilot result",
                required=True,
            )
            results[arm] = json.loads(
                download(
                    f["id"], out / "pilot-result.json", f["sha256Checksum"]
                ).read_text()
            )
            pilot_ok(results[arm], fp, plan, d["arm_folders"][arm], read_meta)
        # Compare the two pilots only under the same full historical evaluation protocol.
        receipt = results[arm]["last_cloud_receipt"]
        # Only our own completed pilot may have advanced this arm since discovery.
        selected = receipt if latest["updates"] < 68 else latest
        refreshed = store.latest_verified(fp)
        check_same_cloud_point(refreshed, selected)
        if selected["updates"] == 68:
            check_same_cloud_point(selected, receipt)
        state["arms"][arm]["cloud_checkpoint"] = refreshed
        name = arm + "-pilot-common-validation.json"
        q = (
            "'"
            + d["folder_id"]
            + "' in parents and trashed=false and name='"
            + name
            + "'"
        )
        existing = (
            api.files()
            .list(
                q=q,
                fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                pageSize=100,
            )
            .execute(num_retries=3)
        )
        f = single_artifact(existing, name)
        if f:
            val = json.loads(
                download(f["id"], out / name, f["sha256Checksum"]).read_text()
            )
        else:
            point = out / "full" / receipt["name"]
            if Path(receipt["name"]).name != receipt["name"]:
                raise ValueError("unsafe point name")
            if not point.is_file():
                point = download(
                    receipt["file_id"], out / "pilot-step68.pt", receipt["sha256"]
                )
            val = full_validation(point, receipt, data, arm, d, runtime)
            torch.cuda.empty_cache()
            check_common_validation(val, receipt)
            write(out / name, val)
            publish(out / name, name)
        check_common_validation(val, receipt)
        for k, key in [
            ("old", "/packed/validation.bin"),
            ("new", "/evaluation/stage1/packed/validation.bin"),
        ]:
            if val["splits"][k]["sha256"] != d["data_files"][arm + key]:
                raise ValueError("validation data mismatch")
        results[arm]["common_validation"] = val
        state["arms"][arm]["common_validation"] = val["splits"]
        report()
    decision = locals().get("decision")
    run_selected_arm_continuation(
        decision=decision,
        state=state,
        root=root,
        data=data,
        repo=repo,
        budgets=budgets,
        d=d,
        report=report,
        write=write,
        publish=publish,
        run_worker=run_worker,
    )

