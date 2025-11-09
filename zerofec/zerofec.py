from .models.answer_selector import AnswerSelector
from .models.question_generator import QuestionGenerator
from .models.question_answerer import QuestionAnswerer
from .models.candidate_generator import CandidateGenerator
from .models.entailment_model import EntailmentModel
from tqdm import tqdm
from typing import List, Dict
import numpy as np

import nltk
nltk.download('punkt')

class ZeroFEC:

    def __init__(self, args) -> None:
        # init all the model
        
        
        self.answer_selector = AnswerSelector(args)    
        self.question_generator = QuestionGenerator(args)
        self.question_answerer = QuestionAnswerer(args)
        self.candidate_generator = CandidateGenerator(args)
        self.entailment_model = EntailmentModel(args)
        
        
        print("Finish loading models.")

    
    def correct(self, sample: Dict):
        '''
        sample is Dict containing at least two fields:
            inputs: str, the claim to be corrected.
            evidence: str, the list of reference article to check against.
        '''

        sample = self.answer_selector.select_answers(sample)
        sample = self.question_generator.generate_questions(sample)
        sample = self.question_answerer.generate_answers(sample)
        sample = self.candidate_generator.generate_candidate(sample)
        sample = self.entailment_model.run_entailment_prediction(sample)

        
        return sample

    def batch_correct(self, samples: List[Dict]):

        return [self.correct(sample) for sample in tqdm(samples, total=len(samples))]

    def analyze_confidence(self, sample: Dict) -> Dict:
        '''
        Analyzes the confidence scores of a corrected sample to provide explainability.

        Args:
            sample: Dict containing correction results with fields:
                - input_claim: original claim
                - final_answer: selected correction
                - correction: list of candidate corrections
                - correction_scores: entailment scores for each correction
                - rouge_scores: ROUGE similarity scores to original claim
                - evidence: list of evidence passages

        Returns:
            Dict containing confidence analysis with fields:
                - final_correction: the selected correction
                - final_entailment_score: entailment confidence (0-1)
                - final_rouge_score: ROUGE similarity to original (0-1)
                - final_combined_score: combined score used for selection
                - confidence_level: 'high', 'medium', or 'low'
                - all_candidates: list of all corrections with their scores
                - is_changed: whether the claim was modified
                - warnings: list of potential issues
                - statistics: overall score statistics
        '''

        if 'final_answer' not in sample:
            return {
                'error': 'Sample has not been processed through correction pipeline',
                'suggestion': 'Run correct() or batch_correct() first'
            }

        analysis = {
            'final_correction': sample['final_answer'],
            'original_claim': sample['input_claim'],
            'is_changed': sample['final_answer'] != sample['input_claim']
        }

        # Find which correction was selected
        if sample.get('correction_scores') and sample.get('rouge_scores'):
            corrections = sample['correction']
            entailment_scores = sample['correction_scores']
            rouge_scores = sample['rouge_scores']
            combined_scores = np.array(entailment_scores) + np.array(rouge_scores)

            selected_idx = np.argmax(combined_scores)

            # Final scores
            analysis['final_entailment_score'] = float(entailment_scores[selected_idx])
            analysis['final_rouge_score'] = float(rouge_scores[selected_idx])
            analysis['final_combined_score'] = float(combined_scores[selected_idx])

            # Confidence level assessment
            entailment_score = analysis['final_entailment_score']
            if entailment_score >= 0.8:
                analysis['confidence_level'] = 'high'
            elif entailment_score >= 0.5:
                analysis['confidence_level'] = 'medium'
            else:
                analysis['confidence_level'] = 'low'

            # All candidates with scores
            analysis['all_candidates'] = []
            for i, (corr, ent, rou, comb) in enumerate(zip(corrections, entailment_scores, rouge_scores, combined_scores)):
                analysis['all_candidates'].append({
                    'rank': i + 1,
                    'correction': corr,
                    'entailment_score': float(ent),
                    'rouge_score': float(rou),
                    'combined_score': float(comb),
                    'is_selected': i == selected_idx
                })

            # Sort by combined score
            analysis['all_candidates'].sort(key=lambda x: x['combined_score'], reverse=True)

            # Statistics
            analysis['statistics'] = {
                'num_candidates': len(corrections),
                'avg_entailment_score': float(np.mean(entailment_scores)),
                'max_entailment_score': float(np.max(entailment_scores)),
                'min_entailment_score': float(np.min(entailment_scores)),
                'avg_rouge_score': float(np.mean(rouge_scores)),
                'score_variance': float(np.var(combined_scores))
            }

            # Warnings
            analysis['warnings'] = []

            if analysis['final_entailment_score'] < 0.5:
                analysis['warnings'].append('Low entailment confidence: correction may not be well-supported by evidence')

            if analysis['final_rouge_score'] > 0.9 and analysis['is_changed']:
                analysis['warnings'].append('High ROUGE score despite change: correction may be nearly identical to original')

            if analysis['final_rouge_score'] < 0.3:
                analysis['warnings'].append('Low ROUGE score: correction differs significantly from original claim')

            if analysis['statistics']['score_variance'] < 0.01:
                analysis['warnings'].append('Low score variance: model may be uncertain between multiple candidates')

            if not analysis['is_changed']:
                analysis['warnings'].append('No correction made: original claim retained (may indicate high original accuracy or low confidence in alternatives)')

        else:
            analysis['error'] = 'No correction scores found in sample'
            analysis['warnings'] = ['Sample may not have completed the entailment scoring step']

        return analysis
