/*
  # Mental Stress Evaluation System Database Schema

  ## Overview
  This migration creates the database structure for the Mental Stress Evaluation Expert System,
  which collects user responses, analyzes mental stress levels, and generates health reports.

  ## New Tables
  
  ### assessments
  Stores each mental health assessment session
  - id (uuid, primary key) - Unique assessment identifier
  - user_name (text) - Name of the person taking assessment (optional for anonymous use)
  - stress_score (integer) - Total calculated stress score (0-22)
  - stress_level (text) - Classification: Low, Moderate, or High
  - key_factors (jsonb) - Array of identified stress factors
  - recommendations (jsonb) - Array of AI-generated recommendations
  - created_at (timestamptz) - When assessment was completed
  - completed (boolean) - Whether assessment is finished

  ### assessment_responses
  Stores individual question responses for each assessment
  - id (uuid, primary key) - Unique response identifier
  - assessment_id (uuid, foreign key) - Links to assessments table
  - question_number (integer) - Question identifier (1-9)
  - question_text (text) - The question asked
  - answer_text (text) - The answer chosen
  - score (integer) - Points for this answer (0-3)
  - category (text) - Question category: mental, sleep, lifestyle
  - created_at (timestamptz) - When response was recorded

  ## Security
  - RLS enabled on all tables
  - Public can insert and read assessments (anonymous usage supported)
  - Data accessible for educational/demo purposes

  ## Notes
  - System supports anonymous usage for privacy
  - Scores range from 0-22 based on 9 questions
  - AI recommendations stored as JSON for flexibility
*/

CREATE TABLE IF NOT EXISTS assessments (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_name text DEFAULT '',
  stress_score integer DEFAULT 0,
  stress_level text DEFAULT '',
  key_factors jsonb DEFAULT '[]'::jsonb,
  recommendations jsonb DEFAULT '[]'::jsonb,
  created_at timestamptz DEFAULT now(),
  completed boolean DEFAULT false
);

CREATE TABLE IF NOT EXISTS assessment_responses (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  assessment_id uuid REFERENCES assessments(id) ON DELETE CASCADE,
  question_number integer NOT NULL,
  question_text text NOT NULL,
  answer_text text NOT NULL,
  score integer NOT NULL,
  category text NOT NULL,
  created_at timestamptz DEFAULT now()
);

ALTER TABLE assessments ENABLE ROW LEVEL SECURITY;
ALTER TABLE assessment_responses ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Anyone can insert assessments"
  ON assessments
  FOR INSERT
  TO anon, authenticated
  WITH CHECK (true);

CREATE POLICY "Anyone can view assessments"
  ON assessments
  FOR SELECT
  TO anon, authenticated
  USING (true);

CREATE POLICY "Anyone can update assessments"
  ON assessments
  FOR UPDATE
  TO anon, authenticated
  USING (true)
  WITH CHECK (true);

CREATE POLICY "Anyone can insert responses"
  ON assessment_responses
  FOR INSERT
  TO anon, authenticated
  WITH CHECK (true);

CREATE POLICY "Anyone can view responses"
  ON assessment_responses
  FOR SELECT
  TO anon, authenticated
  USING (true);

CREATE INDEX IF NOT EXISTS idx_assessment_responses_assessment_id 
  ON assessment_responses(assessment_id);

CREATE INDEX IF NOT EXISTS idx_assessments_created_at 
  ON assessments(created_at DESC);