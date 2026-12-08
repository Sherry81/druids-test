"""Command line interface.

    vton run --product shirt.png --mannequin men_mannequin --category polo
    vton mannequin list | add <image> --id <id> | show <id>
    vton check <file>...
"""

from __future__ import annotations

import json
import sys
from typing import List, Optional

import typer

from .errors import VTONError

app = typer.Typer(add_completion=False, help="Virtual try-on: product photo -> mannequin PNG + transparent PNG")
mq = typer.Typer(help="Manage mannequin references")
app.add_typer(mq, name="mannequin")


def _fail(e: VTONError):
    typer.secho(f"ERROR [{e.kind}] {e}", fg=typer.colors.RED, err=True)
    raise typer.Exit(e.code)


@app.command()
def run(
    product: str = typer.Option(..., "--product", "-p", help="Front view product photo (JPEG/PNG)"),
    mannequin: str = typer.Option("men_mannequin", "--mannequin", "-m", help="Mannequin id (see `vton mannequin list`)"),
    category: Optional[str] = typer.Option(None, "--category", "-c", help="polo|tshirt|midlayer|hoodie|top|shorts|trousers|... (inferred from path if omitted)"),
    detail: List[str] = typer.Option([], "--detail", "-d", help="Optional detail view(s)"),
    name: Optional[str] = typer.Option(None, help="Output basename (default: <folder>-<file> slug)"),
    out: str = typer.Option("outputs", "--out", "-o"),
    backend: str = typer.Option("catvton", help="catvton | replay | warp(test only)"),
    replay_dir: Optional[str] = typer.Option(None, help="With --backend replay: run dir holding candidates/"),
    seeds: str = typer.Option("42,7,123,2024", help="Comma-separated seeds; one candidate per seed"),
    steps: int = typer.Option(50),
    guidance: float = typer.Option(2.5),
    no_parser: bool = typer.Option(False, help="Disable the SegFormer clothes parser"),
    no_shadow: bool = typer.Option(False, help="Disable contact shadow transfer on the mannequin PNG"),
    no_color_match: bool = typer.Option(False),
    hem_y: Optional[int] = typer.Option(None, help="Override hem height (canvas px)"),
    sleeve: Optional[str] = typer.Option(None, help="Override sleeve length: short|long"),
    closure: Optional[str] = typer.Option(None, help="Explicit closure instruction, e.g. zipped|half-open"),
):
    """Generate <name>_mannequin.png and <name>_transparent.png (+ previews and report.json)."""
    from .pipeline import RunConfig
    from .pipeline import run as run_pipeline

    ov = {k: v for k, v in {"hem_y": hem_y, "sleeve": sleeve}.items() if v is not None}
    cfg = RunConfig(
        product=product, mannequin=mannequin, category=category, details=detail, name=name, out_dir=out,
        backend=backend, backend_opts={"replay_dir": replay_dir} if replay_dir else {},
        seeds=[int(s) for s in seeds.split(",") if s.strip()], steps=steps, guidance=guidance,
        use_parser=not no_parser, shadow=not no_shadow, color_match=not no_color_match, overrides=ov,
        closure=closure,
    )
    try:
        rep = run_pipeline(cfg, log=lambda s: typer.echo(s))
    except VTONError as e:
        _fail(e)
    color = typer.colors.GREEN if rep["status"] == "pass" else typer.colors.YELLOW
    typer.secho(f"\nstatus: {rep['status'].upper()}", fg=color, bold=True)
    for f in rep["flags"]:
        typer.secho(f"  - {f}", fg=typer.colors.YELLOW)
    typer.echo(f"mannequin:   {rep['outputs']['mannequin']}")
    typer.echo(f"transparent: {rep['outputs']['transparent']}")


@app.command()
def check(files: List[str]):
    """Validate input files without running generation."""
    from .io_validate import load_image

    bad = 0
    for f in files:
        try:
            li = load_image(f)
            typer.echo(json.dumps({"file": f, "ok": True, "flags": li.flags, **li.metrics}))
        except VTONError as e:
            bad = e.code
            typer.echo(json.dumps({"file": f, "ok": False, **e.to_dict()}))
    raise typer.Exit(bad)


@mq.command("list")
def mq_list():
    from .mannequin import list_mannequins

    for m in list_mannequins():
        typer.echo(m)


@mq.command("add")
def mq_add(image: str, id: str = typer.Option(..., "--id")):
    from .mannequin import add_mannequin

    try:
        m = add_mannequin(image, id)
    except VTONError as e:
        _fail(e)
    typer.echo(f"registered '{m.id}' {m.size[0]}x{m.size[1]} -> {m.root} (check {m.root / 'debug.png'})")


@mq.command("show")
def mq_show(id: str, rebuild: bool = False):
    from .mannequin import load_mannequin

    try:
        m = load_mannequin(id, rebuild=rebuild)
    except VTONError as e:
        _fail(e)
    typer.echo(json.dumps({"size": m.size, "landmarks": m.landmarks}, indent=2))


def main():
    try:
        app()
    except VTONError as e:  # pragma: no cover
        typer.secho(f"ERROR [{e.kind}] {e}", fg=typer.colors.RED, err=True)
        sys.exit(e.code)


if __name__ == "__main__":
    main()
