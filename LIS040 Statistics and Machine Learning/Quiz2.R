library(tidyverse)
acronyms <- read_csv('acronyms.csv')

acronyms <- acronyms %>%
  mutate(log2RT = log2(rt))
  
m <- lm(log2RT ~ type + imageability + n_char, acronyms)  
summary(m)

# Life

life <- read_csv('life.csv')
head(life)
m2 <- lm(expectancy ~ water + wealth + satisfaction, life)
summary(m2)

# grades
grades <- read_csv('grades.csv')
head(grades)

grades %>%
  group_by(internet) %>%
  summarise(final_mean = mean(final), final_sd = sd(final), n = n())

t.test(final ~ internet, data = grades)

# death
death <- read_csv('death.csv')
death <- death %>%
  mutate(temp_jul_z = (temp_jul - mean(temp_jul)) / sd(temp_jul),
         perc_old_z = (perc_old - mean(perc_old)) / sd(perc_old),
         school_z   = (school - mean(school)) / sd(school))

summary(lm(death_rate ~ temp_jul_z + perc_old_z + school_z, data = death))

