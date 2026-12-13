"""CSIRO CASDA TAP + OPAL archive adapter (ASKAP)."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .base import ArchiveAdapter, ObservationRecord

CASDA_TAP_URL = "https://casda.csiro.au/casda_vo_tools/tap"
BEAM_RE = re.compile(r"beam(\d+)", re.IGNORECASE)
SBID_RE = re.compile(r"(?:SB|ASKAP-)(\d+)", re.IGNORECASE)


def _verify_checksum(data_file: Path, checksum_file: Path) -> None:
    text = checksum_file.read_text().strip()
    if not text:
        return
    expected = text.split()[0].lower()
    algo = "sha256" if len(expected) == 64 else ("sha1" if len(expected) == 40 else "md5")
    h = hashlib.new(algo)
    with data_file.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise RuntimeError(f"Checksum mismatch ({algo}) for {data_file.name}: expected {expected}, got {actual}")


def _ensure_ca_bundle() -> None:
    cur = os.environ.get("SSL_CERT_FILE")
    if cur and Path(cur).is_file():
        return
    candidates: list[str] = []
    try:
        import certifi
        candidates.append(certifi.where())
    except ImportError:
        pass
    candidates.extend([
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/certs/ca-bundle.crt",
        "/etc/ssl/certs/ca-certificates.crt",
    ])
    for ca in candidates:
        if ca and Path(ca).is_file():
            os.environ["SSL_CERT_FILE"] = ca
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
            return


class CasdaAdapter(ArchiveAdapter):
    name = "casda"

    def __init__(self, tap_url: str = CASDA_TAP_URL) -> None:
        self.tap_url = tap_url
        self._casda = None
        self._raw_tables: dict[str, object] = {}

    def authenticate(
        self,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
    ) -> None:
        _ensure_ca_bundle()
        from astroquery.casda import Casda

        user = username or os.environ.get("CASDA_USER")
        pw = password or os.environ.get("CASDA_PASSWORD")
        self._casda = Casda()
        if user and pw:
            self._casda.login(username=user, password=pw)
        elif user:
            self._casda.login(username=user)
        else:
            raise RuntimeError("OPAL username required (--user or CASDA_USER).")

    def extract_keys(self, obs_id: str, filename: str) -> tuple[str, str]:
        m_sb = SBID_RE.search(filename) or SBID_RE.search(obs_id)
        sbid = m_sb.group(1) if m_sb else obs_id.replace("ASKAP-", "")
        m_bm = BEAM_RE.search(filename)
        beam = f"beam{int(m_bm.group(1)):02d}" if m_bm else "beam00"
        return sbid, beam

    def query(
        self,
        obs_ids: list[str] | None = None,
        project: str | None = None,
        since: str | None = None,
        coord: tuple[float, float] | None = None,
        radius_deg: float = 2.0,
        sub_ids: list[str] | None = None,
        filename_like: str | None = "%averaged_cal%",
        include_unreleased: bool = False,
        limit: int = 200,
    ) -> list[ObservationRecord]:
        _ensure_ca_bundle()
        from astroquery.casda import Casda
        from astroquery.utils.tap.core import TapPlus

        clauses = ["dataproduct_type = 'visibility'"]
        if filename_like:
            clauses.append(f"filename LIKE '{filename_like.replace(chr(39), chr(39)*2)}'")
        if obs_ids:
            parts = []
            for sb in obs_ids:
                num = re.sub(r"[^0-9]", "", sb)
                if num:
                    parts.append(f"(obs_id = 'ASKAP-{num}' OR obs_id = '{num}' OR filename LIKE '%SB{num}%')")
            if parts:
                clauses.append("(" + " OR ".join(parts) + ")")
        if project:
            clauses.append(f"obs_collection LIKE '%{project.replace(chr(39), chr(39)*2)}%'")
        if since:
            clauses.append(f"obs_release_date >= '{since.replace(chr(39), chr(39)*2)}'")
        if coord is not None:
            ra, dec = coord
            clauses.append(
                f"1 = CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.4f}))"
            )
        if not include_unreleased:
            clauses.append("obs_release_date IS NOT NULL")

        adql = (
            f"SELECT TOP {int(limit)} obs_id, obs_collection, filename, access_url, "
            f"obs_release_date, s_ra, s_dec, t_exptime "
            f"FROM ivoa.obscore WHERE " + " AND ".join(clauses) + " ORDER BY obs_release_date DESC, filename ASC"
        )
        tbl = TapPlus(url=self.tap_url).launch_job_async(adql).get_results()
        if len(tbl) == 0:
            return []
        if not include_unreleased:
            tbl = Casda.filter_out_unreleased(tbl)

        wanted_beams = {int(re.sub(r"[^0-9]", "", s)) for s in sub_ids} if sub_ids else None
        records: list[ObservationRecord] = []
        for i, row in enumerate(tbl):
            fname = str(row["filename"])
            if wanted_beams is not None:
                m = BEAM_RE.search(fname)
                if not (m and int(m.group(1)) in wanted_beams):
                    continue
            sbid, beam = self.extract_keys(str(row["obs_id"]), fname)
            key = f"SB{sbid}_{beam}"
            self._raw_tables[key] = tbl[i : i + 1]
            records.append(
                ObservationRecord(
                    scan_key=key,
                    obs_id=sbid,
                    sub_id=beam,
                    telescope="askap",
                    project=str(row["obs_collection"]),
                    filename=fname,
                    access_url=str(row["access_url"]),
                    release_date=str(row["obs_release_date"])[:10] if row["obs_release_date"] else None,
                    ra_deg=float(row["s_ra"]) if row["s_ra"] is not None else None,
                    dec_deg=float(row["s_dec"]) if row["s_dec"] is not None else None,
                    exptime_s=float(row["t_exptime"]) if row["t_exptime"] is not None else None,
                )
            )
        return records

    def stage_and_download(
        self,
        record: ObservationRecord,
        dest_dir: Path,
        verify_checksum: bool = True,
    ) -> Path:
        if self._casda is None:
            raise RuntimeError("Call authenticate() before stage_and_download().")
        sub_tbl = self._raw_tables.get(record.scan_key)
        if sub_tbl is None:
            raise RuntimeError(f"Record {record.scan_key} did not originate from query() in this session.")
        dest_dir.mkdir(parents=True, exist_ok=True)
        urls = self._casda.stage_data(sub_tbl, verbose=True)
        files = [Path(p) for p in self._casda.download_files(urls, savedir=str(dest_dir))]
        data_files = [p for p in files if not p.name.endswith(".checksum")]
        ck_files = [p for p in files if p.name.endswith(".checksum")]
        if not data_files:
            raise RuntimeError(f"No data archive downloaded for {record.scan_key}")
        if verify_checksum and ck_files:
            _verify_checksum(data_files[0], ck_files[0])
        return data_files[0]
