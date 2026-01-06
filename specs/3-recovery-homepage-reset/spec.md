# Homepage Recovery and Stabilization

## Overview/Context

The current homepage layout is broken and unusable, causing user experience issues. The book content (docs) must be preserved at all costs while stabilizing the project and restoring a clean, professional homepage.

## Scope & Objectives

### In Scope
- Restore homepage to a clean, minimal Docusaurus structure
- Add functional images (hero and section images) using static assets
- Ensure navbar is clean and readable with login/signup links
- Temporarily disable chatbot to achieve stability
- Ensure no runtime errors on localhost
- Maintain all existing book content and routes

### Out of Scope
- Deleting or modifying any docs content
- Touching markdown files inside /docs
- Removing sidebar configuration
- Removing existing routes for chapters
- Adding new features or redesigning the entire site

## Functional Requirements

### FR-1: Homepage Structure
- The homepage must use a clean, minimal Docusaurus structure with default layout patterns (Hero + Sections)
- The layout must be responsive and work across different screen sizes
- The homepage must load without any runtime errors

### FR-2: Images
- Add 1 hero image to the homepage header
- Add 2-3 section images to the feature sections
- All images must be sourced from /static/img directory
- Images must render properly on localhost without errors

### FR-3: Navigation
- The navbar must be clean and readable
- Add Login button that links to /auth/login
- Add Sign Up button that links to /auth/signup
- Maintain existing navigation elements (GitHub link, Book link)

### FR-4: Chatbot (Safe Mode)
- Temporarily disable chatbot mounting on homepage
- Add a TODO comment for re-enabling later
- The goal is stability first, functionality second

## Non-Functional Requirements

### NFR-1: Performance
- The homepage must load quickly without blocking resources
- Images must be properly optimized for web delivery

### NFR-2: Compatibility
- The homepage must work on all modern browsers
- The solution must be compatible with Docusaurus SSR (Server-Side Rendering)

### NFR-3: Stability
- No JavaScript runtime errors should occur on page load
- The page must render properly in both development and production builds

## User Scenarios

### US-1: User visits homepage
- Given a user accesses the homepage
- When the page loads
- Then they should see a clean, professional layout with hero section
- And they should see feature sections with images
- And they should see a functional navbar with all required links
- And there should be no error messages or broken elements

### US-2: User navigates using navbar
- Given a user is on the homepage
- When they click on Login or Sign Up in the navbar
- Then they should be taken to the appropriate authentication page
- And the navigation should be smooth without errors

## Success Criteria

- 100% of homepage visits result in successful page load without JavaScript errors
- Homepage renders with all required elements (hero, sections, images, navbar)
- All existing book content remains accessible and unmodified
- Login and Sign Up buttons function correctly in navbar
- Chatbot is safely disabled with clear path for future re-enablement
- Page load time is under 3 seconds on localhost
- All existing routes to book chapters continue to work as before

## Assumptions

- Static images exist in /static/img directory that can be used for the homepage
- Authentication pages (/auth/login, /auth/signup) already exist and function
- Docusaurus configuration allows for the required navbar modifications
- The existing docs and sidebar configuration will continue to work without changes