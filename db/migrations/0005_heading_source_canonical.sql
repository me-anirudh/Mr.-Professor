-- 0005: allow 'canonical' as a section heading source (Phase 3 structurer: unnumbered
-- standard headings such as References/Acknowledgments that PDF outlines usually omit).
ALTER TABLE sections DROP CONSTRAINT sections_heading_source_check;
ALTER TABLE sections ADD CONSTRAINT sections_heading_source_check
    CHECK (heading_source IN ('outline', 'font_heuristic', 'canonical', 'synthetic'));
