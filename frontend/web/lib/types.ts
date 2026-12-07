export type Star = {
  id: string; name: string; type: string; total: number;
  per_semester: number[]; busiest_semester: number;
  weekly: Record<string, number>; active_weeks: number; sender_count: number;
  names_used: string[]; top_subjects: { subject: string; count: number }[];
  first_seen: string | null; last_seen: string | null;
  reply_gap_hours_median: number | null;
  pos: [number, number, number];
};
export type Link = { source: string; target: string; threads: number; similarity: number; strength: number };
export type Semester = { id: string; label: string; start: string; end: string; partial: boolean };
export type UniverseData = {
  generated: string; semesters: Semester[]; types: Record<string, number>;
  week_range: [string, string]; stars: Star[]; links: Link[];
};