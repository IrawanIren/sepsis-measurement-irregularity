-- Time-stamped lactate measurements, as extracted in [15].
--
-- Arterial, venous, and mixed specimens are combined. Records are keyed by
-- hospital admission; the notebook maps each admission to the index ICU
-- stay of the cohort and treats zero as a missing result.
--
-- Release time. charttime is the time the sample was drawn; it places each
-- result in its hour but says nothing of when the result became available.
-- Cell 17b of the notebook attaches that time, the storage time (storetime)
-- of the same result in labevents of MIMIC-IV (lab_release_times.sql), and
-- Cell 17d evaluates only the patients whose laboratory results had all been
-- released by the prediction time, 2 hours after the end of hour 23.
--
-- Save the result as lactate.csv in the BASE folder.

SELECT
    l.subject_id,
    l.hadm_id,
    l.charttime,
    l.specimen,
    l.lactate
FROM lactate l;
