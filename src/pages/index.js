import React from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import HomepageFeatures from '@site/src/components/HomepageFeatures';
import ChatbotWidget from '@site/src/components/ChatbotWidget';

import styles from './index.module.css';

function HomepageHeader() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <header className={clsx('hero hero--primary', styles.heroBanner)}>
      <div className="container">
        <div className="text--center">
          <img
            src="/img/physical-ai/textbook-cover.svg"
            alt="Physical AI & Humanoid Robotics Cover"
            className={styles.heroBannerImage}
            style={{maxWidth: '300px', height: 'auto', marginBottom: '1rem'}}
          />
        </div>
        <h1 className="hero__title">{siteConfig.title}</h1>
        <p className="hero__subtitle">{siteConfig.tagline}</p>
        <div className="buttons">
          <Link
            className="button button--secondary button--lg"
            to="/docs/intro">
            Start Your Journey
          </Link>
        </div>
      </div>
    </header>
  );
}

export default function Home() {
  const {siteConfig} = useDocusaurusContext();

  return (
    <Layout
      title={`Home`}
      description="An open-source textbook on convergence of robotics, artificial intelligence and embodied cognition">
      <HomepageHeader />
      <main>
        <HomepageFeatures />
      </main>
      <ChatbotWidget />
    </Layout>
  );
}