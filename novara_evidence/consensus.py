"""Conservative audit of target-local evidence and donor consensus."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import unicodedata
from urllib.parse import urlsplit

from .store import EvidenceRecord, SQLiteEvidenceStore


@dataclass(frozen=True)
class EvidenceConsensusReport:
    """A descriptive report; donor evidence never changes the target-only status."""

    assessment_id: str
    target_query_id: str
    minimum_target_sources: int
    target_status: str
    donor_status: str
    target_support_records: int
    target_contradict_records: int
    donor_support_records: int
    donor_contradict_records: int
    target_support_hosts: int
    target_contradict_hosts: int
    donor_support_hosts: int
    donor_contradict_hosts: int
    target_support_content_clusters: int
    target_contradict_content_clusters: int
    donor_support_content_clusters: int
    donor_contradict_content_clusters: int
    donor_support_overlapping_target_clusters: int
    donor_contradict_overlapping_target_clusters: int
    target_support_units: int
    target_contradict_units: int
    donor_support_units: int
    donor_contradict_units: int
    donor_support_concentrated: bool
    donor_corroboration_eligible: bool
    reasons: tuple[str, ...]


def _content_fingerprint(record: EvidenceRecord) -> str:
    text = unicodedata.normalize("NFC", record.text or record.title)
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _host(record: EvidenceRecord) -> str:
    hostname = urlsplit(record.source_uri).hostname
    if not hostname:
        raise ValueError(f"Evidence record {record.evidence_id} has no source hostname.")
    return hostname.casefold().rstrip(".")


def _effective_units(
    records: list[EvidenceRecord],
    excluded_fingerprints: set[str] | None = None,
) -> tuple[int, int, int]:
    excluded = excluded_fingerprints or set()
    eligible_records = [
        record for record in records
        if _content_fingerprint(record) not in excluded
    ]
    hosts = {_host(record) for record in eligible_records}
    content_clusters = {
        _content_fingerprint(record) for record in eligible_records
    }

    # Count a source unit only when one host can be paired with one distinct
    # content cluster. A min(host_count, cluster_count) cap alone is unsafe:
    # the host/content graph may not contain a matching of that size.
    host_to_cluster: dict[str, str] = {}
    clusters_by_host: dict[str, set[str]] = {}
    for record in eligible_records:
        clusters_by_host.setdefault(_host(record), set()).add(
            _content_fingerprint(record)
        )

    def assign(host: str, seen: set[str]) -> bool:
        for cluster in sorted(clusters_by_host[host]):
            if cluster in seen:
                continue
            seen.add(cluster)
            previous_host = host_to_cluster.get(cluster)
            if previous_host is None or assign(previous_host, seen):
                host_to_cluster[cluster] = host
                return True
        return False

    units = sum(
        1 for host in sorted(clusters_by_host)
        if assign(host, set())
    )
    return len(hosts), len(content_clusters), units


def _status(support_units: int, contradict_units: int, minimum: int) -> str:
    if support_units and contradict_units:
        return "mixed"
    if support_units >= minimum:
        return "supports"
    if contradict_units >= minimum:
        return "contradicts"
    return "insufficient"


def audit_assessment_consensus(
    store: SQLiteEvidenceStore,
    assessment_id: str,
    target_query_id: str,
    *,
    min_target_sources: int = 2,
) -> EvidenceConsensusReport:
    """Audit an explicit assessment without allowing donor consensus to overrule target evidence.

    "Source units" are a conservative heuristic: min(distinct hostnames,
    distinct exact-content fingerprints). They are not proof of publisher
    independence. Donor evidence is diagnostic only and is eligible for
    secondary corroboration only when target-local evidence independently
    supports the claim and donor evidence also supports it.
    """
    if not isinstance(store, SQLiteEvidenceStore):
        raise TypeError("store must be a SQLiteEvidenceStore.")
    if not isinstance(assessment_id, str) or not assessment_id.strip():
        raise ValueError("assessment_id must be a non-empty string.")
    if not isinstance(target_query_id, str) or not target_query_id.strip():
        raise ValueError("target_query_id must be a non-empty string.")
    if isinstance(min_target_sources, bool) or not isinstance(min_target_sources, int):
        raise TypeError("min_target_sources must be an integer.")
    if min_target_sources < 1:
        raise ValueError("min_target_sources must be at least 1.")

    assessment = store.get_assessment(assessment_id.strip())
    if assessment is None:
        raise KeyError(f"Unknown assessment_id: {assessment_id}")

    def load(ids: tuple[str, ...]) -> list[EvidenceRecord]:
        records = []
        for evidence_id in ids:
            record = store.get_record(evidence_id)
            if record is None:
                raise KeyError(f"Unknown evidence_id: {evidence_id}")
            records.append(record)
        return records

    support = load(assessment.supporting_evidence_ids)
    contradict = load(assessment.contradicting_evidence_ids)
    target_support = [r for r in support if r.query_id == target_query_id.strip()]
    target_contradict = [r for r in contradict if r.query_id == target_query_id.strip()]
    donor_support = [r for r in support if r.query_id != target_query_id.strip()]
    donor_contradict = [r for r in contradict if r.query_id != target_query_id.strip()]

    ts_hosts, ts_clusters, ts_units = _effective_units(target_support)
    tc_hosts, tc_clusters, tc_units = _effective_units(target_contradict)
    target_fingerprints = {
        _content_fingerprint(record) for record in target_support + target_contradict
    }
    donor_support_overlap = len({
        _content_fingerprint(record) for record in donor_support
    } & target_fingerprints)
    donor_contradict_overlap = len({
        _content_fingerprint(record) for record in donor_contradict
    } & target_fingerprints)
    ds_hosts, ds_clusters, ds_units = _effective_units(
        donor_support, target_fingerprints
    )
    dc_hosts, dc_clusters, dc_units = _effective_units(
        donor_contradict, target_fingerprints
    )

    target_status = _status(ts_units, tc_units, min_target_sources)
    donor_status = _status(ds_units, dc_units, min_target_sources)
    eligible = target_status == "supports" and donor_status == "supports"
    reasons: list[str] = []
    if target_status == "insufficient":
        reasons.append("target-local evidence does not meet the minimum source threshold")
    elif target_status == "contradicts":
        reasons.append("target-local evidence contradicts the claim; donor transfer is vetoed")
    elif target_status == "mixed":
        reasons.append("target-local evidence is conflicting; donor transfer is vetoed")
    if donor_status != "supports":
        reasons.append("donor evidence does not independently meet the support threshold")
    concentrated = len(donor_support) > ds_units
    if concentrated:
        reasons.append("donor support is concentrated in repeated hosts or duplicate content")
    if donor_support_overlap:
        reasons.append("donor support repeats target-local content and is excluded from corroboration")
    if eligible:
        reasons.append("donor evidence is eligible only as secondary corroboration; target status remains unchanged")

    return EvidenceConsensusReport(
        assessment_id=assessment.assessment_id,
        target_query_id=target_query_id.strip(),
        minimum_target_sources=min_target_sources,
        target_status=target_status,
        donor_status=donor_status,
        target_support_records=len(target_support),
        target_contradict_records=len(target_contradict),
        donor_support_records=len(donor_support),
        donor_contradict_records=len(donor_contradict),
        target_support_hosts=ts_hosts,
        target_contradict_hosts=tc_hosts,
        donor_support_hosts=ds_hosts,
        donor_contradict_hosts=dc_hosts,
        target_support_content_clusters=ts_clusters,
        target_contradict_content_clusters=tc_clusters,
        donor_support_content_clusters=ds_clusters,
        donor_contradict_content_clusters=dc_clusters,
        donor_support_overlapping_target_clusters=donor_support_overlap,
        donor_contradict_overlapping_target_clusters=donor_contradict_overlap,
        target_support_units=ts_units,
        target_contradict_units=tc_units,
        donor_support_units=ds_units,
        donor_contradict_units=dc_units,
        donor_support_concentrated=concentrated,
        donor_corroboration_eligible=eligible,
        reasons=tuple(reasons),
    )
