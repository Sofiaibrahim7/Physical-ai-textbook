import React, { useState, useEffect } from 'react';
import { translate } from '@docusaurus/Translate';

const UrduTranslationButton = () => {
  const [isUrdu, setIsUrdu] = useState(false);
  const [loading, setLoading] = useState(false);

  // Simple translation mappings for common terms
  const translationMap = {
    // Navigation and common terms
    'Physical AI & Humanoid Robotics': 'فزیکل ای اور ہیومنوائڈ روبوٹکس',
    'An open-source textbook on convergence of robotics, artificial intelligence and embodied cognition': 'روبوٹکس، مصنوعی ذہانت اور ایمبوڈیڈ کوگنیشن کے اتحاد پر ایک اوپن سورس ٹیکسٹ بک',
    'Book': 'کتاب',
    'Introduction': 'تعارف',
    'Chapter': 'باب',
    'Table of Contents': 'فہرست',
    'Next': 'اگلا',
    'Previous': 'پچھلا',
    'Home': 'ہوم',
    'Docs': 'دستاویزات',
    'GitHub': 'گیتھب',

    // Common robotics terms
    'Robotic Manipulation': 'روبوٹک مینیپولیشن',
    'Dexterous Grasping': 'ڈیکسٹیرس گریسنگ',
    'Physical AI': 'فزیکل ای',
    'Embodied Intelligence': 'ایمبوڈیڈ انٹیلی جنس',
    'Humanoid Robotics': 'ہیومنوائڈ روبوٹکس',
    'Artificial Intelligence': 'مصنوعی ذہانت',
    'Robotics': 'روبوٹکس',
    'Manipulation': 'مینیپولیشن',
    'Grasping': 'گریسنگ',
    'Perception': 'ادراک',
    'Action': 'عمل',

    // Technical terms
    'Force Closure': 'فورس کلوژر',
    'Contact Mechanics': 'کنٹیکٹ مکینکس',
    'Grasp Quality': 'گریسپ کوالٹی',
    'Kinematic Models': 'کنیمیٹک ماڈلز',
    'Dynamic Models': 'ڈائینامک ماڈلز',
    'Machine Learning': 'مشین لرننگ',
    'Deep Learning': 'ڈیپ لرننگ',
    'Reinforcement Learning': 'ریفورسمنٹ لرننگ',
    'Computer Vision': 'کمپیوٹر وژن',
    'Tactile Sensing': 'ٹیکٹائل سینسنگ',
    'Proprioceptive Data': 'پروپریوسیف ڈیٹا',

    // Actions and verbs
    'Navigate': 'سمجھنا',
    'Interact': 'تعامل',
    'Manipulate': 'ہاتھ ڈالنا',
    'Control': 'کنٹرول',
    'Plan': 'منصوبہ بندی',
    'Execute': 'عمل',
    'Learn': 'سیکھنا',
    'Adapt': 'ڈھالنا',
    'Demonstrate': 'ثبوت',
    'Achieve': 'حاصل کرنا',

    // Common sentences
    'This repository contains the complete open textbook': 'یہ ذخیرہ مکمل اوپن ٹیکسٹ بک پر مشتمل ہے',
    'Comprehensive chapters covering all aspects': 'تمام پہلوؤں کو احاطہ کرتے ہوئے جامع ابواب',
    'Theoretical foundations and practical applications': 'نظریاتی بنیادیں اور عملی اطلاق',
    'Open Source': 'کھلا ماخذ',
    'Textbook': 'ٹیکسٹ بک',
    'Research': 'تحقیق',
    'Development': 'ترقی',
    'Community': 'کمیونٹی',
    'License': 'لائسنس',
  };

  const translateText = (text) => {
    // Simple translation by replacing known terms
    let translated = text;
    for (const [english, urdu] of Object.entries(translationMap)) {
      translated = translated.replace(new RegExp(english, 'gi'), (match) => {
        // Preserve capitalization
        if (match === match.toUpperCase()) {
          return urdu.toUpperCase();
        } else if (match === match.toLowerCase()) {
          return urdu.toLowerCase();
        } else if (match[0] === match[0].toUpperCase()) {
          return urdu.charAt(0).toUpperCase() + urdu.slice(1);
        }
        return urdu;
      });
    }
    return translated;
  };

  const toggleTranslation = () => {
    setLoading(true);

    // Simulate processing time
    setTimeout(() => {
      setIsUrdu(!isUrdu);
      setLoading(false);

      // Update page content with translation
      if (!isUrdu) {
        // Translate visible text content
        const elements = document.querySelectorAll('h1, h2, h3, h4, h5, h6, p, li, td, th, span, div, a');
        elements.forEach(element => {
          if (element.children.length === 0) { // Only translate leaf nodes to avoid duplication
            const originalText = element.textContent;
            if (originalText.trim() && !element.dataset.original) {
              element.dataset.original = originalText;
              element.textContent = translateText(originalText);
            }
          }
        });
      } else {
        // Restore original text
        const elements = document.querySelectorAll('[data-original]');
        elements.forEach(element => {
          element.textContent = element.dataset.original;
          delete element.dataset.original;
        });
      }
    }, 500);
  };

  return (
    <div className="urdu-translation-container" style={{ margin: '10px 0' }}>
      <button
        onClick={toggleTranslation}
        disabled={loading}
        className={`urdu-translation-button ${isUrdu ? 'urdu-mode' : 'english-mode'}`}
        style={{
          padding: '8px 16px',
          backgroundColor: isUrdu ? '#25c2a0' : '#6c757d',
          color: 'white',
          border: 'none',
          borderRadius: '4px',
          cursor: loading ? 'not-allowed' : 'pointer',
          fontSize: '14px',
          fontWeight: 'bold',
          transition: 'background-color 0.3s ease',
        }}
      >
        {loading ? 'Processing...' : isUrdu ? 'انگریزی' : 'اردو'}
      </button>
      {isUrdu && (
        <div style={{
          marginTop: '5px',
          fontSize: '12px',
          color: '#6c757d',
          fontStyle: 'italic'
        }}>
          ترجمہ کا نوٹ: یہ ترجمہ خودکار ہے اور درستگی کے لیے تصدیق کی ضرورت ہے
        </div>
      )}
    </div>
  );
};

export default UrduTranslationButton;