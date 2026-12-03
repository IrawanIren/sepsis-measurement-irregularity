-- Release times of the laboratory results (labevents of MIMIC-IV, hosp module).
--
-- charttime is the time the sample was drawn; storetime is the time the
-- result was stored in the laboratory system, when it became available.
-- Cell 17b of the notebook reads these five columns, either from labevents.csv
-- of MIMIC-IV itself or from the result of this query, and matches every
-- result used by the models on admission, sample time, and value. The cell
-- keeps the admissions of the cohort and the samples of hours 0-23 itself.
--
-- Save the result as labevents.csv in the BASE folder (or set PATH_LABEVENTS
-- in Cell 17b).

SELECT
    le.hadm_id,
    le.itemid,
    le.charttime,
    le.storetime,
    le.valuenum
FROM labevents le
WHERE le.hadm_id IS NOT NULL;
