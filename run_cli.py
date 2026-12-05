"""Interactive CLI Runner for Samarth's AI Workbench.

Provides a rich, colored terminal interface for 100% air-gapped, local operations:
- Acoustic Double-Clap Detection & Automatic Voice Activation
- Dynamic Voice Activity Detection (VAD) with Automatic Silence Cutoff
- Autonomous Coding & Sandboxed Self-Healing
- Local RAG Document Ingestion & Querying
- Safe Local File Exploration & Human-in-the-Loop File Editing
- Persistent Session History
- Local Voice Interface (faster-whisper STT & SAPI5 TTS)
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

try:
    import msvcrt
    HAS_MSVCRT = True
except ImportError:
    msvcrt = None
    HAS_MSVCRT = False

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table

from backend.document.extractor import DocumentExtractor
from backend.orchestrator.agent import MasterOrchestrator
from backend.tools.voice_interface import ClapDetector, VoiceInterface

console = Console()


def print_banner() -> None:
    """Display startup banner."""
    banner_text = (
        "[bold cyan]SAMARTH'S AI WORKBENCH[/bold cyan] [green]v2.0 (Air-Gapped & Offline)[/green]\n"
        "[bold yellow]Developed by Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth.[/bold yellow]\n"
        "[dim]Local LLM Orchestration | Hardened Python Sandbox | Local RAG | Acoustic Voice & Clap I/O[/dim]\n\n"
        "[yellow]Microphone & Voice Controls (Full User Control):[/yellow]\n"
        "  [bold]F2[/bold] or [bold]/mic[/bold]            Push-to-Talk: Open mic for 1 speech query, stops on silence\n"
        "  [bold]/mic on[/bold]                 Turn ON continuous microphone voice mode\n"
        "  [bold]/mic off[/bold]                Turn OFF microphone mode (completely closes audio stream)\n"
        "  [bold]/mic [sec][/bold]             Record for fixed duration in seconds (e.g. /mic 5)\n"
        "  [bold]/clap on[/bold] | [bold]/clap off[/bold]  Enable or disable background double-clap detection\n"
        "  [bold]Esc[/bold] (during rec)       Cancel recording immediately and discard audio\n"
        "  [bold]Enter[/bold] (during rec)     Finish speaking immediately and transcribe\n"
        "  [bold]/status[/bold]                Display live audio, model, and system status\n\n"
        "[yellow]Workbench Commands:[/yellow]\n"
        "  [bold]/files[/bold]                 View remembered file locations across sessions\n"
        "  [bold]/tree[/bold]                  Display actual project directory tree on disk\n"
        "  [bold]/new[/bold]                   Start a fresh chat session\n"
        "  [bold]/history[/bold]               Display current session message history\n"
        "  [bold]/rag <filepath>[/bold]      Ingest PDF, Word, Excel, or code file into local RAG\n"
        "  [bold]/confirm <id> <y|n>[/bold]  Confirm or reject a pending file edit/creation ticket\n"
        "  [bold]/tickets[/bold]               View pending edit tickets awaiting confirmation\n"
        "  [bold]/models[/bold]                List locally available models\n"
        "  [bold]/clear[/bold]                 Clear the terminal screen\n"
        "  [bold]/exit[/bold]                 Exit the workbench"
    )
    console.print(Panel(banner_text, border_style="cyan", expand=False))


def check_recording_key_action() -> str | None:
    """Non-blocking keyboard check during voice recording.

    Returns:
        'cancel': User pressed Esc (cancels recording immediately).
        'finish': User pressed Enter or Space (finishes speaking immediately).
        None: No key pressed.
    """
    if not HAS_MSVCRT:
        return None
    if msvcrt.kbhit():
        try:
            ch = msvcrt.getwch()
            if ch == "\x1b":  # Escape key
                return "cancel"
            elif ch in ("\r", "\n", " "):  # Enter or Space key
                return "finish"
            elif ch in ("\x00", "\xe0"):  # Extended key prefix
                _ = msvcrt.getwch()
        except Exception:
            pass
    return None


def is_mic_off_command(text: str) -> bool:
    """Return True if text commands the microphone to turn off."""
    t = text.lower().strip().rstrip(".!?")
    return t in (
        "/mic off", "mic off", "turn off mic", "turn off the mic",
        "stop mic", "stop listening", "mic band karo", "band karo",
        "stop voice", "mute", "mute mic", "quiet", "deactivate mic",
        "off mic", "shut up", "exit voice",
    )


def is_mic_on_command(text: str) -> bool:
    """Return True if text commands the microphone to turn on."""
    t = text.lower().strip().rstrip(".!?")
    return t in (
        "/mic on", "mic on", "turn on mic", "turn on the mic",
        "mic chalu karo", "chalu karo", "start listening",
        "activate mic", "enable mic", "unmute", "listen",
    )


def record_voice_vad(voice: VoiceInterface, max_wait: float = 8.0, silence_duration: float = 0.8) -> tuple[str, bool]:
    """Record microphone audio dynamically using VAD (detects speech onset and stops on silence).

    Returns:
        (transcribed_text, was_cancelled_by_user)
    """
    console.print(
        "\n[bold cyan]🎤 Listening for your voice, Sir...[/bold cyan] "
        "[dim](Speak anytime | Press [bold yellow]Esc[/bold yellow] to cancel | [bold yellow]Enter[/bold yellow] when done)[/dim]"
    )

    speech_detected_printed = False
    cancelled = False

    def on_status(event_type: str, meta: dict):
        nonlocal speech_detected_printed, cancelled
        if event_type == "speaking" and not speech_detected_printed:
            console.print("[bold green]🗣️  Speech detected! Recording... (Speak naturally, stops when you finish)[/bold green]")
            speech_detected_printed = True
        elif event_type == "silence":
            console.print("[bold cyan]⏹️  Speech finished! Transcribing...[/bold cyan]")
        elif event_type == "timeout":
            console.print("[yellow]Sir, no speech was detected within the waiting window.[/yellow]")
        elif event_type == "cancelled":
            cancelled = True
            console.print("[yellow]Recording cancelled by user, Sir.[/yellow]")

    transcribed = voice.listen_vad(
        max_wait_seconds=max_wait,
        silence_duration=silence_duration,
        status_callback=on_status,
        stop_check=check_recording_key_action,
    )
    return transcribed.strip(), cancelled


def record_voice_with_progress(voice: VoiceInterface, seconds: float = 5.0) -> tuple[str, bool]:
    """Record microphone audio displaying a live visual progress countdown with abort support.

    Returns:
        (transcribed_text, was_cancelled_by_user)
    """
    console.print(
        f"\n[bold cyan]🎤 Recording for {seconds:.0f} seconds... Speak now, Sir![/bold cyan] "
        "[dim](Press [bold yellow]Esc[/bold yellow] to cancel | [bold yellow]Enter[/bold yellow] to finish)[/dim]"
    )

    cancelled = False
    with Progress(
        TextColumn("[bold cyan]{task.description}[/bold cyan]"),
        BarColumn(complete_style="green", finished_style="bold green"),
        TextColumn("[bold]{task.completed:.1f}s / {task.total:.1f}s[/bold]"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Recording...", total=seconds)

        def on_progress(elapsed: float, total: float):
            progress.update(task, completed=elapsed)

        def wrapped_stop_check():
            nonlocal cancelled
            action = check_recording_key_action()
            if action == "cancel":
                cancelled = True
            return action

        transcribed = voice.listen(
            duration=seconds,
            progress_callback=on_progress,
            stop_check=wrapped_stop_check,
        )

    if cancelled:
        console.print("[yellow]Recording cancelled by user, Sir.[/yellow]")

    return transcribed.strip(), cancelled


def get_prompt_input(
    clap_event: threading.Event,
    mic_mode: bool = False,
    clap_active: bool = False,
) -> tuple[str, bool]:
    """Capture user keyboard input or return immediately if a double clap is detected or F2 pressed.

    Returns:
        (user_input_str, is_clap_triggered_bool)
    """
    mic_badge = "[bold green]MIC:ON 🎤[/bold green]" if mic_mode else "[bold red]MIC:OFF 🔇[/bold red]"
    if clap_active:
        prompt_prefix = f"[{mic_badge} | [bold green]CLAP:ON 👏[/bold green]] [bold green]Samarth's AI[/bold green] [bold cyan]>[/bold cyan]"
    else:
        prompt_prefix = f"[{mic_badge}] [bold green]Samarth's AI[/bold green] [bold cyan]>[/bold cyan]"

    if not HAS_MSVCRT or not sys.stdin.isatty():
        try:
            line = Prompt.ask(prompt_prefix).strip()
            return line, False
        except (KeyboardInterrupt, EOFError):
            return "/exit", False

    console.print(f"{prompt_prefix} ", end="")
    buffer: list[str] = []

    while True:
        if clap_active and clap_event.is_set():
            clap_event.clear()
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "", True
        elif not clap_active and clap_event.is_set():
            clap_event.clear()

        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(buffer).strip(), False
            elif ch == "\x08":  # Backspace
                if buffer:
                    buffer.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch == "\x03":  # Ctrl+C
                raise KeyboardInterrupt
            elif ch == "\x1a":  # Ctrl+Z
                raise EOFError
            elif ch in ("\x00", "\xe0"):  # Extended / Function keys
                next_ch = msvcrt.getwch()
                if next_ch == "<":  # F2 Function key -> One-Shot Push-to-Talk Mic
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    return "/mic", False
            else:
                buffer.append(ch)
                sys.stdout.write(ch)
                sys.stdout.flush()
        else:
            time.sleep(0.03)


def main() -> None:
    """Run interactive terminal loop."""
    print_banner()

    console.print("[dim]Initializing subsystems for Samarth's AI...[/dim]")
    try:
        orchestrator = MasterOrchestrator()
        extractor = DocumentExtractor()
        voice = VoiceInterface(model_size="tiny.en")
    except Exception as e:
        console.print(f"[bold red]Initialization Error:[/bold red] {e}")
        sys.exit(1)

    # State variables for Mic and Clap control
    # Strictly OFF by default to preserve user privacy and prevent keystroke triggers
    mic_mode = False
    clap_enabled = False

    # Initialize acoustic double-clap detector in background
    clap_event = threading.Event()

    def on_clap_single():
        if clap_enabled:
            sys.stdout.write(" [bold yellow]👏(1/2)[/bold yellow]")
            sys.stdout.flush()

    clap_detector = voice.create_clap_detector(
        on_double_clap=lambda: clap_event.set() if clap_enabled else None,
        on_single_clap=on_clap_single,
        sensitivity="medium",
    )
    # Start thread but immediately pause listener so audio stream is 100% closed
    clap_detector.start()
    clap_detector.pause()

    active_session = orchestrator.chat_history.create_session("Interactive CLI Session")
    console.print(
        f"[green]✔ Samarth's AI is ready to serve you, Sir.[/green] Active Session ID: [bold]{active_session}[/bold]"
    )
    console.print("[dim]Microphone is completely OFF (Muted). Audio stream is closed. Use [bold]/mic[/bold] or press [bold]F2[/bold] whenever you wish to speak.[/dim]\n")

    while True:
        is_voice_input = False
        user_input = ""
        is_clap = False

        if mic_mode:
            # Continuous Voice Mode
            clap_detector.pause()
            mic_badge = "[bold green]MIC:ON 🎤[/bold green]"
            clap_badge = "[bold green]CLAP:ON 👏[/bold green]" if (clap_enabled and clap_detector.is_active) else "[dim]CLAP:OFF[/dim]"
            console.print(f"[{mic_badge} | {clap_badge}] [bold green]Samarth's AI[/bold green] [bold cyan]>[/bold cyan] [italic]Listening... (Esc to stop mic)[/italic]")
            try:
                transcribed, was_cancelled = record_voice_vad(voice)
            except Exception as mic_err:
                console.print(f"[bold red]Microphone Error:[/bold red] {mic_err}\n")
                mic_mode = False
                continue

            if was_cancelled:
                mic_mode = False
                console.print("[bold red]🔇 Microphone turned OFF by user, Sir.[/bold red]\n")
                if clap_enabled:
                    clap_detector.resume()
                continue

            if not transcribed:
                continue

            if is_mic_off_command(transcribed):
                mic_mode = False
                console.print(Panel(
                    "[bold red]🔇 Microphone turned OFF, Sir.[/bold red]\n"
                    "Microphone audio recording stream is now closed.",
                    title="Microphone Status",
                    border_style="red",
                ))
                voice.speak("Sir, microphone is turned off.")
                if clap_enabled:
                    clap_detector.resume()
                continue

            console.print(f"[bold green]✔ Voice Transcribed:[/bold green] \"{transcribed}\"\n")
            user_input = transcribed
            is_voice_input = True
            cmd_lower = user_input.lower().strip()

        else:
            try:
                raw_input, is_clap = get_prompt_input(
                    clap_event=clap_event,
                    mic_mode=mic_mode,
                    clap_active=(clap_enabled and clap_detector.is_active),
                )
            except (KeyboardInterrupt, EOFError):
                console.print("\n[yellow]Sir, shutting down Samarth's AI. Goodbye![/yellow]")
                break

            user_input = raw_input
            cmd_lower = raw_input.lower().strip()

            # Handle Double-Clap Trigger
            if is_clap:
                clap_detector.pause()
                console.print("[bold yellow]👏 Double clap detected! Activating microphone mode...[/bold yellow]")
                try:
                    transcribed, was_cancelled = record_voice_vad(voice)
                except Exception as mic_err:
                    console.print(f"[bold red]Microphone Error:[/bold red] {mic_err}\n")
                    if clap_enabled:
                        clap_detector.resume()
                    continue

                if was_cancelled or not transcribed:
                    if not was_cancelled:
                        console.print(
                            "[yellow]Sir, no speech was detected. "
                            "Please verify your microphone is unmuted and speak clearly.[/yellow]\n"
                        )
                    if clap_enabled:
                        clap_detector.resume()
                    continue

                if is_mic_off_command(transcribed):
                    console.print("[bold red]🔇 Microphone remaining OFF, Sir.[/bold red]\n")
                    voice.speak("Sir, microphone is off.")
                    if clap_enabled:
                        clap_detector.resume()
                    continue

                console.print(f"[bold green]✔ Voice Transcribed:[/bold green] \"{transcribed}\"\n")
                user_input = transcribed
                is_voice_input = True
                cmd_lower = user_input.lower().strip()

        if not user_input:
            continue

        # Command Dispatch
        if cmd_lower in ("/exit", "exit", "quit", ":q"):
            console.print("[yellow]Sir, shutting down Samarth's AI. Goodbye![/yellow]")
            break

        # Screen Clear Command
        if cmd_lower in ("/clear", "clear", "cls"):
            os.system("cls" if os.name == "nt" else "clear")
            print_banner()
            continue

        # Explicit Mic Off Command
        if is_mic_off_command(cmd_lower):
            mic_mode = False
            console.print(Panel(
                "[bold red]🔇 Microphone is OFF, Sir.[/bold red]\n"
                "Microphone audio recording stream is closed.\n"
                "• Press [bold cyan]F2[/bold cyan] or type [bold cyan]/mic[/bold cyan] for one-time push-to-talk\n"
                "• Type [bold cyan]/mic on[/bold cyan] for continuous listening\n"
                "• Double clap is also ready anytime",
                title="Microphone Status",
                border_style="red",
            ))
            console.print()
            continue

        # Explicit Mic On Command
        if is_mic_on_command(cmd_lower):
            mic_mode = True
            console.print(Panel(
                "[bold green]🎤 Microphone Continuous Mode is ON, Sir![/bold green]\n"
                "Samarth's AI will listen for your speech, stop on silence, and speak answers aloud.\n"
                "• Say '[bold yellow]mic off[/bold yellow]' or press [bold yellow]Esc[/bold yellow] at any time to turn off mic.",
                title="Microphone Status",
                border_style="green",
            ))
            console.print()
            continue

        # Mic Toggle Command
        if cmd_lower in ("/mic toggle", "mic toggle", "toggle mic"):
            mic_mode = not mic_mode
            status_text = "[bold green]ON 🎤[/bold green]" if mic_mode else "[bold red]OFF 🔇[/bold red]"
            console.print(f"Sir, microphone continuous mode is now {status_text}.\n")
            continue

        # Clap Control Commands
        if cmd_lower in ("/clap off", "clap off", "disable clap", "/clap disable"):
            clap_enabled = False
            clap_detector.pause()
            console.print("[bold yellow]🔇 Acoustic double-clap detection is now DISABLED and audio stream closed, Sir.[/bold yellow]\n")
            continue

        if cmd_lower in ("/clap on", "clap on", "enable clap", "/clap enable"):
            clap_enabled = True
            if not mic_mode:
                clap_detector.resume()
            console.print("[bold green]👏 Acoustic double-clap detection is now ENABLED, Sir.[/bold green]\n")
            continue

        # Status Command
        if cmd_lower in ("/status", "status"):
            table = Table(title="Samarth's AI System Status")
            table.add_column("Component", style="bold cyan")
            table.add_column("Status", style="white")
            table.add_column("Details", style="dim")

            mic_status = "[bold green]ON (Continuous)[/bold green]" if mic_mode else "[bold red]OFF (Muted)[/bold red]"
            mic_detail = "Actively listening for voice" if mic_mode else "Push-to-talk (F2 / /mic) ready"
            table.add_row("Microphone", mic_status, mic_detail)

            clap_status = "[bold green]ACTIVE[/bold green]" if (clap_enabled and clap_detector.is_active) else "[dim]PAUSED / OFF[/dim]"
            clap_detail = "Listening for 2 claps" if (clap_enabled and clap_detector.is_active) else "Audio stream fully closed"
            table.add_row("Clap Detector", clap_status, clap_detail)

            model_name = orchestrator.registry.get_reasoning_model()
            table.add_row("LLM Engine", f"[bold green]{model_name}[/bold green]", "100% VRAM / Fast Local Response")

            mem_count = len(orchestrator.file_memory.get_recent_files(limit=100))
            table.add_row("File Memory", f"[cyan]{mem_count} files remembered[/cyan]", "Persistent SQLite file storage")

            table.add_row("Active Session", f"[dim]{active_session}[/dim]", "Session conversation history")

            console.print(table)
            console.print()
            continue

        # Explicit /mic Command (Push-to-Talk or duration)
        elif cmd_lower.startswith("/mic") or cmd_lower in ("mic", "/voice", "voice"):
            clap_detector.pause()
            parts = cmd_lower.split()
            # If duration specified (e.g. /mic 7), use fixed countdown; otherwise use dynamic VAD
            if len(parts) > 1 and parts[1] not in ("on", "off", "toggle"):
                try:
                    duration = float(parts[1])
                    duration = max(2.0, min(duration, 30.0))
                except ValueError:
                    duration = 5.0
                try:
                    transcribed, was_cancelled = record_voice_with_progress(voice, seconds=duration)
                except Exception as mic_err:
                    console.print(f"[bold red]Microphone Error:[/bold red] {mic_err}\n")
                    if clap_enabled and not mic_mode:
                        clap_detector.resume()
                    continue
            else:
                try:
                    transcribed, was_cancelled = record_voice_vad(voice)
                except Exception as mic_err:
                    console.print(f"[bold red]Microphone Error:[/bold red] {mic_err}\n")
                    if clap_enabled and not mic_mode:
                        clap_detector.resume()
                    continue

            if was_cancelled or not transcribed:
                if not was_cancelled:
                    console.print(
                        "[yellow]Sir, no speech was detected. "
                        "Please verify your microphone is unmuted and speak clearly.[/yellow]\n"
                    )
                if clap_enabled and not mic_mode:
                    clap_detector.resume()
                continue

            if is_mic_off_command(transcribed):
                mic_mode = False
                console.print("[bold red]🔇 Microphone turned OFF, Sir.[/bold red]\n")
                voice.speak("Sir, microphone is turned off.")
                if clap_enabled and not mic_mode:
                    clap_detector.resume()
                continue

            console.print(f"[bold green]✔ Voice Transcribed:[/bold green] \"{transcribed}\"\n")
            user_input = transcribed
            is_voice_input = True
            cmd_lower = user_input.lower().strip()

        elif not user_input:
            continue

        # Command Dispatch
        if cmd_lower in ("/exit", "exit", "quit", ":q"):
            console.print("[yellow]Sir, shutting down Samarth's AI. Goodbye![/yellow]")
            break

        elif cmd_lower in ("/clap", "clap", "/handsfree", "handsfree"):
            console.print(
                Panel(
                    "[bold green]👏 Hands-Free Double Clap Mode Active![/bold green]\n\n"
                    "Clap twice anytime to activate microphone and speak.\n"
                    "Samarth's AI will detect your speech, stop on silence, and answer aloud.\n"
                    "Press [bold yellow]Ctrl+C[/bold yellow] anytime to return to keyboard prompt.",
                    title="Hands-Free Mode",
                    border_style="green",
                )
            )
            while True:
                try:
                    clap_event.clear()
                    clap_detector.resume()
                    console.print("[dim]Waiting for 2 claps... (or press Ctrl+C to exit)[/dim]")
                    while not clap_event.is_set():
                        time.sleep(0.1)
                    clap_event.clear()
                    clap_detector.pause()
                    console.print("\n[bold yellow]👏 Double clap detected! Activating microphone...[/bold yellow]")
                    transcribed, was_cancelled = record_voice_vad(voice)
                    if was_cancelled or not transcribed:
                        if not was_cancelled:
                            console.print("[yellow]Sir, no speech detected.[/yellow]\n")
                        continue
                    console.print(f"[bold green]✔ Voice Transcribed:[/bold green] \"{transcribed}\"\n")

                    # Process request with live token streaming
                    is_streamed = [False]
                    status = console.status("[bold cyan]Samarth's AI is processing your request...[/bold cyan]")
                    status.start()

                    def on_clap_token(chunk: str):
                        if status:
                            try:
                                status.stop()
                            except Exception:
                                pass
                        if not is_streamed[0]:
                            is_streamed[0] = True
                            console.print("\n[bold cyan]● Intent: GENERAL[/bold cyan] [dim](Engine: Samarth's AI)[/dim]\n")
                        sys.stdout.write(chunk)
                        sys.stdout.flush()

                    try:
                        resp = orchestrator.process(
                            prompt=transcribed,
                            session_id=active_session,
                            stream_callback=on_clap_token,
                        )
                    except Exception as proc_err:
                        err_str = str(proc_err)
                        if "timed out" in err_str.lower():
                            console.print(f"[bold yellow]⚠️ Local AI server timed out:[/bold yellow] {proc_err}")
                            console.print("[dim]Sir, I have reset the request pipeline. Please try your prompt again.[/dim]\n")
                        else:
                            console.print(f"[bold red]Processing Error:[/bold red] {proc_err}\n")
                        continue
                    finally:
                        if status:
                            try:
                                status.stop()
                            except Exception:
                                pass

                    if is_streamed[0]:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    else:
                        console.print(Markdown(resp.response_text))
                    console.print()

                    honorific = orchestrator._detect_honorific(transcribed)
                    spoken_summary = voice.format_spoken_response(
                        resp.intent, resp.response_text, honorific=honorific
                    )
                    console.print(f"[dim]🔊 Speaking ({honorific}):[/dim] [italic]\"{spoken_summary}\"[/italic]")
                    voice.speak(spoken_summary)
                    console.print()
                except KeyboardInterrupt:
                    console.print("\n[yellow]Exiting hands-free clap mode.[/yellow]\n")
                    if clap_enabled and not mic_mode:
                        clap_detector.resume()
                    break
            continue

        elif cmd_lower in ("/files", "files", "/remembered", "remembered"):
            files = orchestrator.file_memory.get_recent_files(limit=25)
            if not files:
                console.print("[dim]Sir, no file locations currently recorded in memory.[/dim]\n")
            else:
                table = Table(title="Remembered File Locations (Persistent Memory)")
                table.add_column("File Name", style="bold cyan")
                table.add_column("Language", style="green")
                table.add_column("Action", style="yellow")
                table.add_column("Path", style="white")
                table.add_column("Last Accessed", style="dim")

                for f in files:
                    time_str = f.last_accessed_at[11:19] if len(f.last_accessed_at) >= 19 else f.last_accessed_at
                    table.add_row(f.file_name, f.language or "-", f.action, f.file_path, time_str)

                console.print(table)
                console.print()
            continue

        elif cmd_lower in ("/clap-test", "clap-test", "/test-mic", "test-mic"):
            clap_detector.pause()
            console.print("\n[bold cyan]🎙️ Starting 5-second Microphone & Clap Sensitivity Test...[/bold cyan]")
            console.print("[dim]Clap your hands near the laptop now to see the audio peak response![/dim]\n")

            with Progress(
                TextColumn("[bold cyan]{task.description}[/bold cyan]"),
                BarColumn(complete_style="yellow", finished_style="bold green"),
                TextColumn("[bold]{task.completed:.1f}s / 5.0s[/bold]"),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("Listening...", total=5.0)

                def on_meter(peak: float, rms: float, is_clap: bool):
                    progress.update(task, advance=0.03)

                stats = voice.test_microphone_levels(duration=5.0, callback=on_meter)

            detected_msg = (
                "[bold green]✔ Your microphone is detecting claps properly![/bold green]"
                if stats["claps_detected"] > 0
                else "[yellow]No claps detected during test. Tip: Clap firmly within 1 meter of your laptop screen.[/yellow]"
            )
            console.print(Panel(
                f"[bold]Max Peak Level:[/bold] {stats['max_peak']:.5f}\n"
                f"[bold]Ambient Noise RMS:[/bold] {stats['avg_rms']:.5f}\n"
                f"[bold]Clap Frames Detected:[/bold] {stats['claps_detected']}\n\n"
                + detected_msg,
                title="Microphone & Clap Test Results",
                border_style="green" if stats["claps_detected"] > 0 else "yellow",
            ))
            console.print()
            if clap_enabled and not mic_mode:
                clap_detector.resume()
            continue

        elif cmd_lower.startswith("/tree") or cmd_lower in ("tree",) or cmd_lower.startswith("tree "):
            parts = user_input.split(maxsplit=1)
            target_path = parts[1].strip().strip("\"'") if len(parts) > 1 else "."
            tree_output = orchestrator.file_manager.list_directory_tree(path=target_path, max_depth=3)
            is_file = orchestrator.file_manager._resolve_safe_path(target_path).is_file()
            if is_file:
                title_text = f"File Details: {target_path}"
            elif target_path != ".":
                title_text = f"Directory Tree: {target_path}"
            else:
                title_text = "Project Directory Tree"
            console.print(Panel(tree_output, title=title_text, border_style="cyan"))
            console.print()
            continue

        elif cmd_lower == "/new":
            active_session = orchestrator.chat_history.create_session("Interactive CLI Session")
            console.print(f"[green]Sir, started new session:[/green] [bold]{active_session}[/bold]\n")
            continue

        elif cmd_lower == "/history":
            history = orchestrator.chat_history.get_session_history(active_session)
            if not history:
                console.print("[dim]Sir, no messages recorded in current session yet.[/dim]\n")
            else:
                table = Table(title=f"Session History ({active_session})")
                table.add_column("Time", style="dim")
                table.add_column("Role", style="bold")
                table.add_column("Content Preview", style="white")
                table.add_column("Model / Tools", style="cyan")

                for msg in history:
                    meta = msg.model_used or ", ".join(msg.tools_invoked) or "-"
                    preview = msg.content[:80].replace("\n", " ") + ("..." if len(msg.content) > 80 else "")
                    table.add_row(msg.timestamp[11:19], msg.role, preview, meta)

                console.print(table)
                console.print()
            continue

        elif cmd_lower.startswith("/rag") or cmd_lower in ("rag",):
            parts = user_input.split(maxsplit=1)
            subcmd = parts[1].strip() if len(parts) > 1 else ""

            if not subcmd or subcmd.lower() in ("status", "info"):
                kb_count = orchestrator.vector_store.count()
                console.print(Panel(
                    f"[bold cyan]Local Air-Gapped RAG Knowledge Base[/bold cyan]\n\n"
                    f"• [bold]Vector Database:[/bold] ChromaDB (Local Persistent)\n"
                    f"• [bold]Embedding Engine:[/bold] {orchestrator.vector_store.embedding_model}\n"
                    f"• [bold]Indexed Chunks:[/bold] [bold green]{kb_count}[/bold green]\n\n"
                    f"[yellow]Available Commands:[/yellow]\n"
                    f"  [cyan]/rag <file_path>[/cyan]     - Ingest document (PDF, Word, Excel, Markdown, Code, TXT)\n"
                    f"  [cyan]/rag query <prompt>[/cyan]  - Query knowledge base directly\n"
                    f"  [cyan]/rag reset[/cyan]          - Clear all indexed chunks\n"
                    f"  Or simply ask any question about your documents in natural language!",
                    title="RAG Knowledge Base Status",
                    border_style="blue",
                ))
                console.print()
                continue

            if subcmd.lower() in ("reset", "clear"):
                orchestrator.vector_store.reset_collection()
                console.print("[bold yellow]✔ ChromaDB knowledge base reset. Total indexed chunks: 0[/bold yellow]\n")
                continue

            # Check if this is a query command (/rag query <question> or /rag ask <question>)
            if subcmd.lower().startswith("query ") or subcmd.lower().startswith("ask ") or subcmd.lower().startswith("search "):
                user_input = subcmd
                # Fall through to general processing below
            else:
                # File ingestion mode
                file_path = subcmd.strip('"').strip("'")
                path_obj = Path(file_path)
                if not path_obj.exists():
                    doc_cand = Path("documents") / file_path
                    if doc_cand.exists():
                        path_obj = doc_cand

                if not path_obj.exists():
                    # Check if user meant a query without the 'query' keyword
                    if len(subcmd.split()) > 2 and not any(subcmd.endswith(ext) for ext in (".pdf", ".docx", ".xlsx", ".txt", ".md", ".py", ".json")):
                        user_input = f"/rag query {subcmd}"
                        # Fall through to general processing
                    else:
                        console.print(f"[red]Sir, file not found: {file_path}[/red]\n[dim]Tip: Provide a valid file path, or run '/rag query <question>' to ask questions.[/dim]\n")
                        continue
                else:
                    with console.status(f"[cyan]Ingesting and embedding {path_obj.name}...[/cyan]"):
                        try:
                            ids = extractor.ingest_into_vector_store(
                                file_path=path_obj,
                                vector_store=orchestrator.vector_store,
                            )
                            console.print(
                                f"[bold green]✔ Ingested {len(ids)} chunks[/bold green] from `{path_obj.name}` into ChromaDB."
                            )
                            console.print(
                                f"[dim]Total indexed chunks in knowledge base: {orchestrator.vector_store.count()}[/dim]\n"
                            )
                        except Exception as ingest_err:
                            console.print(f"[bold red]Ingestion failed:[/bold red] {ingest_err}\n")
                    continue

        elif cmd_lower.startswith("/confirm"):
            parts = user_input.split()
            if len(parts) < 3:
                console.print("[red]Usage: /confirm <ticket_id> <yes|no>[/red]")
                continue
            ticket_id = parts[1].strip()
            decision_str = parts[2].strip().lower()
            approved = decision_str in ("yes", "y", "true", "1", "approve")

            result = orchestrator.file_manager.confirm_file_edit(ticket_id, approved=approved)
            if result.get("success"):
                if approved:
                    action_msg = "Created" if result.get("is_new_file") else "Updated"
                    console.print(f"[bold green]✔ {action_msg} File![/bold green] {result['message']}")
                else:
                    console.print(f"[yellow]Sir, edit discarded.[/yellow] {result['message']}")
            else:
                console.print(f"[bold red]Error:[/bold red] {result.get('message')}")
            console.print()
            continue

        elif cmd_lower == "/tickets":
            pending = orchestrator.file_manager.get_pending_tickets()
            if not pending:
                console.print("[dim]Sir, no pending edit tickets.[/dim]\n")
            else:
                for t in pending:
                    type_str = "NEW FILE" if t.is_new_file else "EDIT"
                    console.print(Panel(
                        f"[bold cyan]Ticket ID:[/bold cyan] {t.ticket_id} [bold yellow]({type_str})[/bold yellow]\n"
                        f"[bold]Target File:[/bold] {t.file_path}\n"
                        f"[bold]Reason:[/bold] {t.reason}\n\n"
                        f"[yellow]Diff Preview:[/yellow]\n{t.diff_preview[:400]}...",
                        title=f"Pending Ticket: {t.ticket_id}",
                        border_style="yellow",
                    ))
                console.print()
            continue

        elif cmd_lower == "/models":
            try:
                models = orchestrator.ollama.list_models()
                console.print(Panel("\n".join([f"- [cyan]{m}[/cyan]" for m in models]), title="Installed Models"))
            except Exception as e:
                console.print(f"[red]Failed to retrieve models:[/red] {e}")
            console.print()
            continue

        # General / Natural Language Prompt Processing
        clap_detector.pause()
        is_streamed = [False]
        status = console.status("[bold cyan]Samarth's AI is processing your request...[/bold cyan]")
        status.start()

        def on_stream_token(chunk: str):
            if status:
                try:
                    status.stop()
                except Exception:
                    pass
            if not is_streamed[0]:
                is_streamed[0] = True
                console.print(f"\n[bold cyan]● Intent: GENERAL[/bold cyan] [dim](Engine: Samarth's AI)[/dim]\n")
            sys.stdout.write(chunk)
            sys.stdout.flush()

        try:
            response = orchestrator.process(
                prompt=user_input,
                session_id=active_session,
                stream_callback=on_stream_token,
            )
        except Exception as proc_err:
            if status:
                try:
                    status.stop()
                except Exception:
                    pass
            err_str = str(proc_err)
            if "timed out" in err_str.lower():
                console.print(f"[bold yellow]⚠️ Local AI server timed out:[/bold yellow] {proc_err}")
                console.print("[dim]Sir, I have reset the request pipeline. Please try your prompt again.[/dim]\n")
            else:
                console.print(f"[bold red]Processing Error:[/bold red] {proc_err}\n")
            if clap_enabled and not mic_mode:
                clap_detector.resume()
            continue
        finally:
            if status:
                try:
                    status.stop()
                except Exception:
                    pass

        if is_streamed[0]:
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            # Render Response Visuals on Screen
            intent_color = {
                "CODING": "magenta",
                "RAG_QUERY": "blue",
                "FILE_SEARCH": "green",
                "FILE_EDIT": "yellow",
                "GENERAL": "cyan",
            }.get(response.intent, "white")

            console.print(f"\n[{intent_color}]● Intent: {response.intent}[/{intent_color}] [dim](Engine: {response.model_used})[/dim]")

            # Render directory tree or file details if present
            if response.intent == "FILE_SEARCH" and "tree" in response.data:
                target_p = response.data.get("target_path", ".")
                is_f = response.data.get("is_file", False)
                if is_f:
                    title_text = f"File Details: {target_p}"
                elif target_p != ".":
                    title_text = f"Directory Tree: {target_p}"
                else:
                    title_text = "Project Directory Tree"
                console.print(Panel(response.data["tree"], title=title_text, border_style="green"))

            # Render syntax-highlighted code if coding
            elif response.intent == "CODING" and "coding_result" in response.data:
                code = response.data["coding_result"].get("final_code", "")
                lang = response.data["coding_result"].get("language", "python")
                syntax_lang = lang if lang in ("c", "cpp", "javascript", "html", "powershell", "bash", "json", "css", "python", "java", "rust", "go") else "python"
                if code:
                    console.print(Syntax(code, syntax_lang, theme="monokai", line_numbers=True))
                console.print(Markdown(response.response_text))
            else:
                console.print(Markdown(response.response_text))

        console.print()

        # Audio Output: ONLY speak if user invoked via /mic or double-clap
        if is_voice_input:
            honorific = orchestrator._detect_honorific(user_input)
            spoken_summary = voice.format_spoken_response(
                intent=response.intent,
                text=response.response_text,
                honorific=honorific,
            )
            console.print(f"[dim]🔊 Speaking ({honorific}):[/dim] [italic]\"{spoken_summary}\"[/italic]")
            try:
                voice.speak(spoken_summary)
            except Exception as spk_err:
                pass

        # Resume clap detector for next user input if enabled
        if clap_enabled and not mic_mode:
            clap_detector.resume()

    clap_detector.stop()


if __name__ == "__main__":
    main()
